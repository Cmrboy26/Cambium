"""A deeper spatial voxel agent that can be trained with registered PPO."""

from dataclasses import asdict, dataclass, field

from torch import nn

from simulator.training.agent_api import Capabilities, register_agent
from simulator.training.agents.example_actor_critic import SpatialVoxelAgent, VoxelOptions
from simulator.training.model_options import resolve_options


@dataclass(frozen=True)
class DeepVoxelOptions:
    channels: int = field(default=8, metadata={"min": 1, "max": 128})
    hidden_dim: int = field(default=64, metadata={"min": 1, "max": 4096})
    hidden_layers: int = field(default=3, metadata={"min": 2, "max": 8})


class DeepVoxelAgent(SpatialVoxelAgent):
    """Reuse the spatial voxel encoder with additional dense hidden layers."""

    def __init__(self, *, observation_spec, action_spec, options):
        if not isinstance(options, DeepVoxelOptions):
            raise ValueError("DeepVoxelAgent requires DeepVoxelOptions")
        options, _ = resolve_options(DeepVoxelOptions, asdict(options))
        super().__init__(observation_spec=observation_spec, action_spec=action_spec,
                         options=VoxelOptions(channels=options.channels, hidden_dim=options.hidden_dim))
        for _ in range(options.hidden_layers - 1):
            self.hidden.append(nn.Linear(options.hidden_dim, options.hidden_dim))
            self.hidden.append(nn.ReLU())


register_agent("deep_voxel", 1, DeepVoxelAgent, options_type=DeepVoxelOptions,
               capabilities=Capabilities(host=True, resident=True))
