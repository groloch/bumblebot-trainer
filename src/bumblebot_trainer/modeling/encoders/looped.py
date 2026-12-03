import torch
import torch.nn as nn

from .encoder import Encoder
from .cfc import EncoderLayer
from ...config import LoopedEncoderConfig


class LoopedEncoder(Encoder):
    """Chessformer stack with shared weights across repeated passes."""
    def __init__(self, config: LoopedEncoderConfig, **kwargs):
        super().__init__(config)

        num_pre_layers = (config.num_layers - config.num_looped_layers) // 2

        self.pre = nn.ModuleList(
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
                for _ in range(num_pre_layers)
            ]
        )

        self.core = nn.ModuleList(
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
                for _ in range(config.num_looped_layers)
            ]
        )

        self.post = nn.ModuleList(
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
                for _ in range(num_pre_layers)
            ]
        )

        self.shared_gen = nn.Linear(config.gen_dim, 4096)
        self.latent_norm = nn.RMSNorm(config.hidden_size)

        self.history_embed = nn.Linear(13*7, config.compressed_dim)
        self.legal_embeds = nn.Linear(64, config.compressed_dim)
        self.attacks_embeds = nn.Linear(64, config.compressed_dim)

        self.alpha = nn.Parameter(torch.randn(1) * 0.02)
        self.layer_dropout = config.layer_dropout_max > 0.0

    def forward(
            self,
            x: torch.Tensor,
            *,
            loops: int,
            loops_losses: int,
            progress: float = 0.0,
            **kwargs) -> list[torch.Tensor]:
        history = kwargs.get('history')
        if history is None:
            # One zero token represents missing history because Smolgen averages it.
            history = x.new_zeros((x.size(0), 1, self.history_embed.in_features))
        kwargs['history'] = self.history_embed(history)
        kwargs['legal'] = self.legal_embeds(kwargs['legal'])
        kwargs['attacks'] = self.attacks_embeds(kwargs['attacks'])

        finals = []

        for p, layer in enumerate(self.pre):
            x = layer(
                x,
                self.shared_gen,
                layer_idx=p,
                layer_dropout=self.layer_dropout,
                progress=progress,
                **kwargs
            )

        e = x

        alpha = nn.functional.sigmoid(self.alpha)

        for loop in range(loops):

            for l, layer in enumerate(self.core):
                x = layer(
                    x,
                    self.shared_gen,
                    layer_idx=len(self.pre)+l,
                    layer_dropout=self.layer_dropout,
                    progress=progress,
                    **kwargs
                )
            x = alpha * e + (1-alpha) * x
            e = x

            if loops - loop <= loops_losses:
                finals.append(x)

        for _p, layer in enumerate(self.post):
            finals = [layer(
                _x,
                self.shared_gen,
                layer_idx=len(self.pre)+len(self.core)+_p,
                layer_dropout=self.layer_dropout,
                progress=progress,
                **kwargs
            ) for _x in finals]

        finals = [self.latent_norm(_x) for _x in finals]

        return finals
