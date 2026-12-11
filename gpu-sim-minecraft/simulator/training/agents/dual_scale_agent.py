"""Dual-scale 3D CNN voxel agent registered for host and CUDA-resident PPO."""

from dataclasses import asdict, dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from simulator.training.agent_api import Agent, Capabilities, ModelOutput, register_agent
from simulator.training.model_options import resolve_options


@dataclass(frozen=True)
class DualScaleOptions:
    """Configurable trunk width for DualScaleAgent."""

    hidden_dim: int = field(default=128, metadata={"min": 1, "max": 4096})


class DualScaleAgent(Agent):
    """Dual-scale 3D CNN actor-critic with vertical preservation for parkour and voxel navigation."""

    def __init__(self, *, observation_spec, action_spec, options):
        super().__init__(observation_spec, action_spec)
        if not isinstance(options, DualScaleOptions):
            raise ValueError("DualScaleAgent requires DualScaleOptions")
        options, _ = resolve_options(DualScaleOptions, asdict(options))
        fields = {item.name: item for item in observation_spec.fields}
        if (set(fields) != {"scalar", "match", "voxels"}
                or fields["scalar"].dtype != torch.float32 or len(fields["scalar"].shape) != 1
                or fields["match"].dtype != torch.float32 or len(fields["match"].shape) != 1
                or fields["voxels"].dtype != torch.uint8 or fields["voxels"].shape != (5, 9, 9)
                or fields["voxels"].categories != (0, 1, 2, 3, 4)):
            raise ValueError("DualScaleAgent requires scalar, match and five-category Bridge voxels")

        # 3-layer 3D CNN over stacked (fine + coarse) 4-channel voxel grids (Air channel dropped).
        # Input: (B, 8, 5, 9, 9) -> MaxPool3d(1, 2, 2) preserves Y=5 -> (B, 16, 5, 4, 4) -> Flatten 1280.
        self.spatial_conv = nn.Sequential(
            nn.Conv3d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.spatial_fc = nn.Sequential(nn.Linear(16 * 5 * 4 * 4, 128), nn.ReLU())
        aux_dim = fields["scalar"].shape[0] + fields["match"].shape[0]
        self.aux_fc = nn.Sequential(nn.Linear(aux_dim, 32), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(128 + 32, options.hidden_dim), nn.Tanh())

        self.heads = nn.ModuleDict({
            head.name: nn.Linear(options.hidden_dim, len(head.choices))
            for head in action_spec.heads
        })
        self.value_head = nn.Linear(options.hidden_dim, 1)

        # Orthogonal initialization with parkour-friendly inductive priors.
        for module in self.heads.values():
            nn.init.orthogonal_(module.weight, gain=0.01)
            nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)
        with torch.no_grad():
            if "pitch" in self.heads:
                self.heads["pitch"].bias[self.heads["pitch"].out_features // 2] = 2.0
            if "yaw" in self.heads:
                self.heads["yaw"].bias[self.heads["yaw"].out_features // 2] = 2.0
            if "movement" in self.heads:
                forward_idx = 1 if self.heads["movement"].out_features == 9 else 0
                self.heads["movement"].bias[forward_idx] = 1.0

    def forward(self, obs):
        if obs.spec != self.observation_spec or len(obs.batch_shape) != 1:
            raise ValueError("DualScale observation spec or batch shape differs")
        one_hot = F.one_hot(obs.voxels.to(torch.long), num_classes=5).movedim(-1, 1).to(dtype=obs.scalar.dtype)
        fine = one_hot[:, 1:, ...]  # Drop Air channel (0) -> (B, 4, 5, 9, 9)
        coarse_pooled = F.max_pool3d(fine, kernel_size=(1, 3, 3), stride=(1, 3, 3))
        coarse = coarse_pooled.repeat_interleave(3, dim=-2).repeat_interleave(3, dim=-1)
        spatial = torch.cat((fine, coarse), dim=1)  # (B, 8, 5, 9, 9)

        spatial_emb = self.spatial_fc(self.spatial_conv(spatial))
        aux_emb = self.aux_fc(torch.cat((obs.scalar, obs.match), dim=-1))
        features = self.trunk(torch.cat((spatial_emb, aux_emb), dim=-1))
        return ModelOutput(
            {head.name: self.heads[head.name](features) for head in self.action_spec.heads},
            self.value_head(features).squeeze(-1),
        )


register_agent("dual_scale_3d", 1, DualScaleAgent, options_type=DualScaleOptions,
               capabilities=Capabilities(host=True, resident=True))
