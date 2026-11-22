import torch
import torch.nn as nn

from .encoder import Encoder
from .cfc import EncoderLayer
from ...config import LoopedEncoderConfig


class LoopedEncoder(Encoder):
    """Chessformer stack with shared weights across repeated passes."""
    def __init__(self, config: LoopedEncoderConfig, **kwargs):
        super().__init__(config)

        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    num_heads=config.num_heads,
                    compressed_dim=config.compressed_dim,
                    smolgen_dim=config.smolgen_dim,
                    gen_dim=config.gen_dim,
                    n_layers=config.num_layers,
                    layer_dropout_max=config.layer_dropout_max,
                    **kwargs
                )
                for _ in range(config.num_layers)
            ]
        )
        self.shared_gen = nn.Linear(config.gen_dim, 4096)
        self.latent_norm = nn.RMSNorm(config.hidden_size)
        self.layer_dropout = config.layer_dropout_max > 0.0

    def forward(
            self,
            x: torch.Tensor,
            *,
            loops: int,
            loops_losses: int,
            progress: float = 0.0,
            **kwargs) -> list[torch.Tensor]:
        finals = []

        for loop in range(loops):
            for i, layer in enumerate(self.layers):
                x = layer(
                    x,
                    self.shared_gen,
                    layer_idx=i,
                    layer_dropout=self.layer_dropout,
                    progress=progress,
                    **kwargs
                )
            x = self.latent_norm(x)

            if loops - loop <= loops_losses:
                finals.append(x)

        return finals
