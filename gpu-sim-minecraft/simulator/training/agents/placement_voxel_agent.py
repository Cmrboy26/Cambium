"""Spatial PPO-compatible agent using solid, air, and placement-target voxels."""

from dataclasses import asdict, dataclass, field

import torch
from torch import nn

from simulator.training.agent_api import Agent, Capabilities, ModelOutput, register_agent
from simulator.training.model_options import resolve_options


@dataclass(frozen=True)
class PlacementVoxelOptions:
    channels: int = field(default=8, metadata={"min": 1, "max": 128})
    hidden_dim: int = field(default=64, metadata={"min": 1, "max": 4096})


class PlacementVoxelAgent(Agent):
    def __init__(self, *, observation_spec, action_spec, options):
        super().__init__(observation_spec, action_spec)
        if not isinstance(options, PlacementVoxelOptions):
            raise ValueError("PlacementVoxelAgent requires PlacementVoxelOptions")
        options, _ = resolve_options(PlacementVoxelOptions, asdict(options))
        fields = {item.name: item for item in observation_spec.fields}
        if (set(fields) != {"scalar", "match", "voxels"}
                or fields["scalar"].dtype != torch.float32 or len(fields["scalar"].shape) != 1
                or fields["match"].dtype != torch.float32 or len(fields["match"].shape) != 1
                or fields["voxels"].dtype != torch.uint8 or fields["voxels"].shape != (5, 9, 9)
                or fields["voxels"].categories != (0, 1, 2)
                or fields["voxels"].perspective != "actor_feet_yaw_placement_v1"):
            raise ValueError("PlacementVoxelAgent requires the placement-voxel Bridge observation")
        self.encoder = nn.Sequential(
            nn.Conv3d(1, options.channels, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv3d(options.channels, options.channels, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool3d((2, 3, 3)), nn.Flatten())
        width = fields["scalar"].shape[0] + fields["match"].shape[0] + options.channels * 18
        self.hidden = nn.Sequential(nn.Linear(width, options.hidden_dim), nn.ReLU())
        self.heads = nn.ModuleDict({head.name: nn.Linear(options.hidden_dim, len(head.choices))
                                    for head in action_spec.heads})
        self.value_head = nn.Linear(options.hidden_dim, 1)

    def forward(self, obs):
        if obs.spec != self.observation_spec or len(obs.batch_shape) != 1:
            raise ValueError("Placement voxel observation spec or batch shape differs")
        voxels = obs.voxels.to(obs.scalar.dtype)
        voxels = (voxels - 3 * (obs.voxels == 2).to(obs.scalar.dtype)).unsqueeze(1)
        features = self.hidden(torch.cat((obs.scalar, obs.match, self.encoder(voxels)), dim=-1))
        return ModelOutput({head.name: self.heads[head.name](features) for head in self.action_spec.heads},
                           self.value_head(features).squeeze(-1))


register_agent("placement_voxel", 1, PlacementVoxelAgent, options_type=PlacementVoxelOptions,
               capabilities=Capabilities(host=True, resident=True))
