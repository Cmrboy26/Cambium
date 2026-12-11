"""Central dependency-injected 3D CNN agent and architecture registry for parkour."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from simulator.training.agent_api import Agent, Capabilities, ModelOutput, register_agent
from simulator.training.model_options import resolve_options


VOXEL_SHAPE = (5, 9, 9)
SUPPORTED_VOXEL_SHAPES = ((5, 9, 9), (6, 9, 13))
_ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
}


class VoxelInputEncoder(nn.Module, ABC):
    """Strategy interface mapping raw uint8 (B, 5, 9, 9) voxels to float (B, C, 5, 9, 9)."""

    out_channels: int

    @abstractmethod
    def forward(self, voxels: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        raise NotImplementedError


def _solid_blocks_channel(voxels: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return ((voxels >= 1) & (voxels <= 3)).to(dtype=dtype).unsqueeze(1)


def _coarse_pool_3x3(tensor: torch.Tensor) -> torch.Tensor:
    height, right, forward = tensor.shape[-3:]
    pad_r = (-right) % 3
    pad_f = (-forward) % 3
    padded = F.pad(tensor, (0, pad_f, 0, pad_r)) if (pad_r or pad_f) else tensor
    pooled = F.max_pool3d(padded, kernel_size=(1, 3, 3), stride=(1, 3, 3))
    upsampled = pooled.repeat_interleave(3, dim=-2).repeat_interleave(3, dim=-1)
    return upsampled[..., :height, :right, :forward]


class BlocksOnlyVoxelEncoder(VoxelInputEncoder):
    """Collapse all solid block IDs (1=base, 2=own, 3=opponent) into 1 binary channel."""

    out_channels = 1

    def forward(self, voxels: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return _solid_blocks_channel(voxels, dtype)


def _build_diamond_mask(shape: tuple[int, int, int]) -> torch.Tensor:
    height, right, forward = shape
    forward_limit = max(float(forward - 5), 4.25)
    dr = torch.arange(right, dtype=torch.float32) - 4.0
    df = torch.arange(forward, dtype=torch.float32) - 4.0
    grid_r, grid_f = torch.meshgrid(dr, df, indexing="ij")
    ahead = (grid_f / (forward_limit + 0.5)) ** 2 + (grid_r / 4.25) ** 2 <= 1.0
    behind = (grid_f.abs() + grid_r.abs()) <= 5.0
    mask_2d = torch.where(grid_f >= 0.0, ahead, behind).to(dtype=torch.float32)
    return mask_2d.view(1, 1, 1, right, forward).expand(1, 1, height, right, forward).clone()


class DiamondBlocksVoxelEncoder(VoxelInputEncoder):
    """Collapse solid blocks (1..3) into 1 channel masked to a reachable jump diamond."""

    out_channels = 1

    def __init__(self) -> None:
        super().__init__()
        self._mask_cache: dict[tuple[tuple[int, int, int], torch.device, torch.dtype], torch.Tensor] = {}

    def forward(self, voxels: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        shape = tuple(int(dim) for dim in voxels.shape[-3:])
        key = (shape, voxels.device, dtype)
        mask = self._mask_cache.get(key)
        if mask is None:
            mask = _build_diamond_mask(shape).to(device=voxels.device, dtype=dtype)
            self._mask_cache[key] = mask
        return _solid_blocks_channel(voxels, dtype) * mask


class DiamondDualScaleVoxelEncoder(VoxelInputEncoder):
    """Stack diamond-masked fine solid blocks with unmasked 3x3 max-pooled coarse solid blocks."""

    out_channels = 2

    def __init__(self) -> None:
        super().__init__()
        self._diamond = DiamondBlocksVoxelEncoder()

    def forward(self, voxels: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        fine = self._diamond(voxels, dtype)
        coarse = _coarse_pool_3x3(_solid_blocks_channel(voxels, dtype))
        return torch.cat((fine, coarse), dim=1)


class AllCategoriesVoxelEncoder(VoxelInputEncoder):
    """One-hot encode non-air voxel categories (1..4) into 4 channels."""

    out_channels = 4

    def forward(self, voxels: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return F.one_hot(voxels.to(torch.long), num_classes=5).movedim(-1, 1)[:, 1:, ...].to(dtype=dtype)


class DualScaleVoxelEncoder(VoxelInputEncoder):
    """Stack fine 4-channel voxels with a horizontally 3x3 max-pooled coarse copy (8 channels)."""

    out_channels = 8

    def forward(self, voxels: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        fine = F.one_hot(voxels.to(torch.long), num_classes=5).movedim(-1, 1)[:, 1:, ...].to(dtype=dtype)
        coarse = _coarse_pool_3x3(fine)
        return torch.cat((fine, coarse), dim=1)


class CoordConvVoxelEncoder(VoxelInputEncoder):
    """Wrap any VoxelInputEncoder to append 3 normalized (dy, dr, df) coordinate channels."""

    def __init__(self, inner: VoxelInputEncoder) -> None:
        super().__init__()
        self.inner = inner
        self.out_channels = inner.out_channels + 3
        self._coord_cache: dict[tuple[tuple[int, int, int], torch.device, torch.dtype], torch.Tensor] = {}

    def forward(self, voxels: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        encoded = self.inner(voxels, dtype)
        batch = encoded.shape[0]
        shape = tuple(int(dim) for dim in encoded.shape[-3:])
        key = (shape, encoded.device, dtype)
        coords = self._coord_cache.get(key)
        if coords is None:
            height, right, forward = shape
            dy = torch.linspace(-1.0, 1.0, height, device=encoded.device, dtype=dtype).view(1, 1, height, 1, 1)
            dr = torch.linspace(-1.0, 1.0, right, device=encoded.device, dtype=dtype).view(1, 1, 1, right, 1)
            df = torch.linspace(-1.0, 1.0, forward, device=encoded.device, dtype=dtype).view(1, 1, 1, 1, forward)
            coords = torch.cat((
                dy.expand(1, 1, height, right, forward),
                dr.expand(1, 1, height, right, forward),
                df.expand(1, 1, height, right, forward),
            ), dim=1).contiguous()
            self._coord_cache[key] = coords
        return torch.cat((encoded, coords.expand(batch, -1, -1, -1, -1)), dim=1)


VOXEL_ENCODERS: dict[str, Callable[[], VoxelInputEncoder]] = {
    "blocks_only": BlocksOnlyVoxelEncoder,
    "diamond_blocks": DiamondBlocksVoxelEncoder,
    "diamond_dual_scale": DiamondDualScaleVoxelEncoder,
    "all_categories": AllCategoriesVoxelEncoder,
    "dual_scale": DualScaleVoxelEncoder,
}


class Conv3dSpatialBackbone(nn.Module):
    """Configurable 3D CNN spatial encoder with automatic flatten-width inference."""

    def __init__(
        self,
        in_channels: int,
        conv_channels: Sequence[int] = (8, 16),
        pool_mode: Literal["horizontal_2x2", "padded_2x2", "adaptive_2x3x3", "none"] = "horizontal_2x2",
        spatial_dim: int = 64,
        activation: Literal["relu", "gelu", "tanh"] = "relu",
        voxel_shape: tuple[int, int, int] = VOXEL_SHAPE,
        layer_norm: bool = False,
    ):
        super().__init__()
        if in_channels < 1 or not conv_channels:
            raise ValueError("Conv3dSpatialBackbone requires positive in_channels and at least one conv layer")
        if pool_mode not in ("horizontal_2x2", "padded_2x2", "adaptive_2x3x3", "none"):
            raise ValueError(f"Unsupported pool_mode: {pool_mode!r}")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"Unsupported activation: {activation!r}")

        act_factory = _ACTIVATIONS[activation]
        layers: list[nn.Module] = []
        prev = in_channels
        for idx, width in enumerate(conv_channels):
            layers.append(nn.Conv3d(prev, width, kernel_size=3, padding=1))
            layers.append(act_factory())
            if idx == 0 and pool_mode == "horizontal_2x2":
                # Keep all vertical Y slices separated while halving horizontal X/Z.
                layers.append(nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)))
            elif idx == 0 and pool_mode == "padded_2x2":
                # Pad 1 on each horizontal border so odd grids (e.g. 9x13 -> 5x7) retain +8/+4 edges.
                layers.append(nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2), padding=(0, 1, 1)))
            prev = width
        if pool_mode == "adaptive_2x3x3":
            layers.append(nn.AdaptiveAvgPool3d((2, 3, 3)))
        layers.append(nn.Flatten())
        self.conv = nn.Sequential(*layers)

        with torch.no_grad():
            flat_dim = self.conv(torch.zeros(1, in_channels, *voxel_shape)).shape[1]
        proj: list[nn.Module] = [nn.Linear(flat_dim, spatial_dim), act_factory()]
        if layer_norm:
            proj.append(nn.LayerNorm(spatial_dim))
        self.projection = nn.Sequential(*proj)
        self.out_dim = spatial_dim

    def forward(self, spatial: torch.Tensor) -> torch.Tensor:
        return self.projection(self.conv(spatial))


class HeadInitializer(ABC):
    """Strategy interface for actor/critic head initialization."""

    @abstractmethod
    def initialize(self, heads: nn.ModuleDict, value_head: nn.Linear) -> None:
        raise NotImplementedError


class OrthogonalHeadInitializer(HeadInitializer):
    """Standard PPO orthogonal initialization with optional parkour movement/camera priors."""

    def __init__(self, *, parkour_priors: bool = True):
        self.parkour_priors = parkour_priors

    def initialize(self, heads: nn.ModuleDict, value_head: nn.Linear) -> None:
        for module in heads.values():
            nn.init.orthogonal_(module.weight, gain=0.01)
            nn.init.zeros_(module.bias)
        nn.init.orthogonal_(value_head.weight, gain=1.0)
        nn.init.zeros_(value_head.bias)
        if not self.parkour_priors:
            return
        with torch.no_grad():
            if "pitch" in heads:
                heads["pitch"].bias[heads["pitch"].out_features // 2] = 2.0
            if "yaw" in heads:
                heads["yaw"].bias[heads["yaw"].out_features // 2] = 2.0
            if "movement" in heads:
                forward_idx = 1 if heads["movement"].out_features == 9 else 0
                heads["movement"].bias[forward_idx] = 1.0


@dataclass(frozen=True)
class ParkourCnnOptions:
    """Console-editable CNN architecture hyperparameters saved in every run/checkpoint."""

    voxel_mode: Literal["blocks_only", "diamond_blocks", "diamond_dual_scale", "all_categories", "dual_scale"] = field(
        default="blocks_only",
        metadata={"label": "Voxel input mode",
                  "help": "blocks_only (1ch), diamond_blocks (1ch masked), diamond_dual_scale (2ch fine diamond + coarse), all_categories (4ch), or dual_scale (8ch)"},
    )
    conv_channels: list[int] = field(
        default_factory=lambda: [8, 16],
        metadata={"label": "Conv3d channels", "help": "JSON list of 1-4 Conv3d channel widths, e.g. [8, 16]"},
    )
    pool_mode: Literal["horizontal_2x2", "padded_2x2", "adaptive_2x3x3", "none"] = field(
        default="horizontal_2x2",
        metadata={"label": "Spatial pooling",
                  "help": "horizontal_2x2, padded_2x2 (preserves odd edges), adaptive_2x3x3, or none"},
    )
    activation: Literal["relu", "gelu", "tanh"] = field(
        default="relu",
        metadata={"label": "CNN activation"},
    )
    spatial_dim: int = field(default=64, metadata={"min": 16, "max": 1024, "label": "Spatial embedding dim"})
    aux_dim: int = field(default=32, metadata={"min": 8, "max": 512, "label": "Aux embedding dim"})
    hidden_dim: int = field(default=128, metadata={"min": 16, "max": 4096, "label": "Trunk hidden dim"})
    parkour_priors: bool = field(default=True, metadata={"label": "Parkour bias priors"})
    coord_conv: bool = field(default=False, metadata={"label": "Append CoordConv (dy, dr, df)"})
    layer_norm: bool = field(default=False, metadata={"label": "LayerNorm on spatial/aux embeddings"})
    separate_value_trunk: bool = field(default=False, metadata={"label": "Separate critic trunk"})

    def validate_options(self):
        if not 1 <= len(self.conv_channels) <= 4:
            raise ValueError("conv_channels must contain 1 to 4 layers")
        if any(type(width) is not int or not 1 <= width <= 256 for width in self.conv_channels):
            raise ValueError("Each conv_channels width must be an integer in [1, 256]")


def _parkour_v7_preset(
    conv_channels: list[int],
    *,
    spatial_dim: int,
    aux_dim: int,
    hidden_dim: int,
    voxel_mode: str = "diamond_dual_scale",
) -> ParkourCnnOptions:
    return ParkourCnnOptions(
        voxel_mode=voxel_mode, conv_channels=conv_channels, pool_mode="padded_2x2",
        activation="relu", spatial_dim=spatial_dim, aux_dim=aux_dim, hidden_dim=hidden_dim,
        parkour_priors=True, coord_conv=True, layer_norm=True, separate_value_trunk=True,
    )


CNN_PRESETS: dict[str, ParkourCnnOptions] = {
    "blocks_only_fast": ParkourCnnOptions(
        voxel_mode="blocks_only", conv_channels=[8, 16], pool_mode="horizontal_2x2",
        activation="relu", spatial_dim=64, aux_dim=32, hidden_dim=128, parkour_priors=True,
    ),
    "diamond_blocks_fast": ParkourCnnOptions(
        voxel_mode="diamond_blocks", conv_channels=[8, 16], pool_mode="horizontal_2x2",
        activation="relu", spatial_dim=64, aux_dim=32, hidden_dim=128, parkour_priors=True,
    ),
    "diamond_dual_scale_fast": ParkourCnnOptions(
        voxel_mode="diamond_dual_scale", conv_channels=[8, 16], pool_mode="horizontal_2x2",
        activation="relu", spatial_dim=64, aux_dim=32, hidden_dim=128, parkour_priors=True,
    ),
    "diamond_dual_scale_deep": ParkourCnnOptions(
        voxel_mode="diamond_dual_scale", conv_channels=[16, 32, 16], pool_mode="horizontal_2x2",
        activation="relu", spatial_dim=128, aux_dim=32, hidden_dim=128, parkour_priors=True,
    ),
    "parkour_pro": _parkour_v7_preset([16, 32, 32], spatial_dim=128, aux_dim=64, hidden_dim=256),
    "parkour_pro_fine": _parkour_v7_preset(
        [16, 32, 32], spatial_dim=128, aux_dim=64, hidden_dim=256, voxel_mode="diamond_blocks",
    ),
    "parkour_tapered": _parkour_v7_preset([16, 32, 16], spatial_dim=128, aux_dim=64, hidden_dim=192),
    "parkour_fast_2layer": _parkour_v7_preset([16, 32], spatial_dim=128, aux_dim=64, hidden_dim=192),
    "parkour_fast_2layer_fine": _parkour_v7_preset(
        [16, 32], spatial_dim=128, aux_dim=64, hidden_dim=192, voxel_mode="diamond_blocks",
    ),
    "parkour_compact": _parkour_v7_preset([8, 16], spatial_dim=64, aux_dim=32, hidden_dim=128),
    "blocks_only_deep": ParkourCnnOptions(
        voxel_mode="blocks_only", conv_channels=[16, 32, 16], pool_mode="horizontal_2x2",
        activation="relu", spatial_dim=128, aux_dim=32, hidden_dim=128, parkour_priors=True,
    ),
    "dual_scale_v1": ParkourCnnOptions(
        voxel_mode="dual_scale", conv_channels=[16, 32, 16], pool_mode="horizontal_2x2",
        activation="relu", spatial_dim=128, aux_dim=32, hidden_dim=128, parkour_priors=True,
    ),
    "categories_compact": ParkourCnnOptions(
        voxel_mode="all_categories", conv_channels=[8, 16], pool_mode="adaptive_2x3x3",
        activation="relu", spatial_dim=64, aux_dim=32, hidden_dim=128, parkour_priors=True,
    ),
}


def build_parkour_cnn_components(
    options: ParkourCnnOptions,
    aux_in_dim: int,
    voxel_shape: tuple[int, int, int] = VOXEL_SHAPE,
) -> tuple[VoxelInputEncoder, Conv3dSpatialBackbone, nn.Module, nn.Module, HeadInitializer]:
    """Assemble default DI components from a ParkourCnnOptions record."""
    voxel_encoder: VoxelInputEncoder = VOXEL_ENCODERS[options.voxel_mode]()
    if options.coord_conv:
        voxel_encoder = CoordConvVoxelEncoder(voxel_encoder)
    spatial_backbone = Conv3dSpatialBackbone(
        in_channels=voxel_encoder.out_channels,
        conv_channels=options.conv_channels,
        pool_mode=options.pool_mode,
        spatial_dim=options.spatial_dim,
        activation=options.activation,
        voxel_shape=voxel_shape,
        layer_norm=options.layer_norm,
    )
    act_factory = _ACTIVATIONS[options.activation]
    aux_layers: list[nn.Module] = [nn.Linear(aux_in_dim, options.aux_dim), act_factory()]
    if options.layer_norm:
        aux_layers.append(nn.LayerNorm(options.aux_dim))
    aux_encoder = nn.Sequential(*aux_layers)
    trunk = nn.Sequential(nn.Linear(spatial_backbone.out_dim + options.aux_dim, options.hidden_dim), nn.Tanh())
    initializer = OrthogonalHeadInitializer(parkour_priors=options.parkour_priors)
    return voxel_encoder, spatial_backbone, aux_encoder, trunk, initializer


class ParkourCnnAgent(Agent):
    """Central dependency-injected 3D CNN agent for host and CUDA-resident PPO."""

    def __init__(
        self,
        *,
        observation_spec,
        action_spec,
        options: ParkourCnnOptions | None = None,
        voxel_encoder: VoxelInputEncoder | None = None,
        spatial_backbone: nn.Module | None = None,
        aux_encoder: nn.Module | None = None,
        trunk: nn.Module | None = None,
        head_initializer: HeadInitializer | None = None,
    ):
        super().__init__(observation_spec, action_spec)
        options = ParkourCnnOptions() if options is None else options
        if not isinstance(options, ParkourCnnOptions):
            raise ValueError("ParkourCnnAgent requires ParkourCnnOptions")
        options, _ = resolve_options(ParkourCnnOptions, asdict(options))
        self.options = options

        fields = {item.name: item for item in observation_spec.fields}
        if (set(fields) != {"scalar", "match", "voxels"}
                or fields["scalar"].dtype != torch.float32 or len(fields["scalar"].shape) != 1
                or fields["match"].dtype != torch.float32 or len(fields["match"].shape) != 1
                or fields["voxels"].dtype != torch.uint8 or fields["voxels"].shape not in SUPPORTED_VOXEL_SHAPES
                or fields["voxels"].categories != (0, 1, 2, 3, 4)):
            raise ValueError("ParkourCnnAgent requires scalar, match and five-category Bridge voxels")

        aux_in_dim = fields["scalar"].shape[0] + fields["match"].shape[0]
        default_voxel, default_spatial, default_aux, default_trunk, default_init = build_parkour_cnn_components(
            options, aux_in_dim, fields["voxels"].shape,
        )
        self.voxel_encoder = default_voxel if voxel_encoder is None else voxel_encoder
        self.spatial_backbone = default_spatial if spatial_backbone is None else spatial_backbone
        self.aux_encoder = default_aux if aux_encoder is None else aux_encoder
        self.trunk = default_trunk if trunk is None else trunk
        self.value_trunk = (
            nn.Sequential(
                nn.Linear(self.spatial_backbone.out_dim + options.aux_dim, options.hidden_dim),
                nn.Tanh(),
            )
            if options.separate_value_trunk and trunk is None
            else None
        )
        initializer = default_init if head_initializer is None else head_initializer

        self.heads = nn.ModuleDict({
            head.name: nn.Linear(options.hidden_dim, len(head.choices))
            for head in action_spec.heads
        })
        self.value_head = nn.Linear(options.hidden_dim, 1)
        initializer.initialize(self.heads, self.value_head)

    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        *,
        observation_spec,
        action_spec,
        **injected,
    ) -> "ParkourCnnAgent":
        if preset_name not in CNN_PRESETS:
            raise ValueError(f"Unknown CNN preset {preset_name!r}; expected one of {sorted(CNN_PRESETS)}")
        return cls(observation_spec=observation_spec, action_spec=action_spec,
                   options=CNN_PRESETS[preset_name], **injected)

    def forward(self, obs):
        if obs.spec != self.observation_spec or len(obs.batch_shape) != 1:
            raise ValueError("Parkour CNN observation spec or batch shape differs")
        spatial = self.voxel_encoder(obs.voxels, obs.scalar.dtype)
        spatial_emb = self.spatial_backbone(spatial)
        aux_emb = self.aux_encoder(torch.cat((obs.scalar, obs.match), dim=-1))
        combined = torch.cat((spatial_emb, aux_emb), dim=-1)
        features = self.trunk(combined)
        value_features = features if self.value_trunk is None else self.value_trunk(combined)
        return ModelOutput(
            {head.name: self.heads[head.name](features) for head in self.action_spec.heads},
            self.value_head(value_features).squeeze(-1),
        )


register_agent("parkour_cnn", 1, ParkourCnnAgent, options_type=ParkourCnnOptions,
               capabilities=Capabilities(host=True, resident=True))
