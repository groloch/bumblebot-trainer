import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import Encoder, EncoderOutput
from ...config import CFEncoderConfig
from ..utils import RotaryEmbedding


class FFN(nn.Module):
    """SwiGLU FFN layer: down(silu(gate(x)) * up(x)), as in
    https://arxiv.org/abs/2002.05202
    """
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        self.gate = nn.Linear(hidden_size, intermediate_size)
        self.up = nn.Linear(hidden_size, intermediate_size)
        self.down = nn.Linear(intermediate_size, hidden_size)

        self.down.is_residual_tail = True

        self.norm = nn.RMSNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _x = self.norm(x)

        _x = F.silu(self.gate(_x)) * self.up(_x)
        # _x = F.silu(self.up(_x))
        _x = self.down(_x)

        return x + _x


class MHA(nn.Module):
    """Multi-head self-attention with a learned Smolgen bias."""
    def __init__(
            self,
            hidden_size: int,
            num_heads: int,
            compressed_dim: int,
            smolgen_dim: int,
            gen_dim: int,
            **kwargs):
        super().__init__()
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.qkv = nn.Linear(hidden_size, hidden_size * 3)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj.is_residual_tail = True # init helper
        self.norm = nn.RMSNorm(hidden_size)

        self.smolgen = Smolgen(
            hidden_size=hidden_size,
            compressed_dim=compressed_dim,
            smolgen_dim=smolgen_dim,
            gen_dim=gen_dim,
            num_heads=num_heads
        )

        self.qnorm = nn.RMSNorm(hidden_size)
        self.knorm = nn.RMSNorm(hidden_size)
        self.rope = RotaryEmbedding(self.head_dim)

        # self.short_conv = nn.Conv2d(
        #     hidden_size*3,
        #     hidden_size*3,
        #     kernel_size=3,
        #     groups=hidden_size*3,
        #     padding='same'
        # )
        # self.scn = nn.RMSNorm(hidden_size*3)

    def forward(self, x: torch.Tensor, shared_gen: nn.Module, **kwargs) -> torch.Tensor:
        B, N, D = x.shape

        _x: torch.Tensor = self.norm(x)

        qkv: torch.Tensor = self.qkv(_x) # B N 3D
        # qkv = qkv + self.scn(
        #     self.short_conv(
        #         qkv.view(B, 8, 8, 3*D).permute(0, 3, 1, 2)
        #     ).permute(0, 2, 3, 1).reshape(B, N, 3*D)
        # )

        q, k, v = qkv.chunk(3, dim=-1)

        q = self.qnorm(q)
        k = self.knorm(k)

        q = q.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        q = self.rope(q)
        k = self.rope(k)

        bias = self.smolgen(shared_gen, kwargs['legal'], kwargs['history'], kwargs['attacks'])
        _x = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)

        _x = _x.transpose(1, 2).reshape(B, N, self.hidden_size)
        _x = self.out_proj(_x)

        return x + _x


class Smolgen(nn.Module):
    """Smolgen: geometric attention bias for chess modeling:
    https://arxiv.org/abs/2409.12272
    """
    def __init__(
            self,
            hidden_size: int,
            compressed_dim: int,
            smolgen_dim: int,
            gen_dim: int,
            num_heads: int):
        super().__init__()

        self.hidden_size = hidden_size
        self.compressed_dim = compressed_dim
        self.smolgen_dim = smolgen_dim
        self.num_heads = num_heads
        self.gen_dim = gen_dim

        self.l_proj = nn.Linear(self.compressed_dim, gen_dim*num_heads)
        self.nl = nn.RMSNorm(gen_dim*num_heads)

        self.h_proj = nn.Linear(self.compressed_dim, gen_dim*num_heads)
        self.nh = nn.RMSNorm(gen_dim*num_heads)

        self.a_proj = nn.Linear(self.compressed_dim, gen_dim*num_heads)
        self.na = nn.RMSNorm(gen_dim*num_heads)

    def forward(self, shared_gen: nn.Module, legal: torch.Tensor, history: torch.Tensor, attacks: torch.Tensor) -> torch.Tensor:
        B = legal.size(0)

        l = self.nl(F.silu(self.l_proj(legal))).mean(dim=1, keepdim=False).view(B, self.num_heads, self.gen_dim)
        h = self.nh(F.silu(self.h_proj(history))).mean(dim=1, keepdim=False).view(B, self.num_heads, self.gen_dim)
        a = self.na(F.silu(self.a_proj(attacks))).mean(dim=1, keepdim=False).view(B, self.num_heads, self.gen_dim)

        b: torch.Tensor = shared_gen(h+l+a)
        b = b.reshape(B, self.num_heads, 64, 64)

        return b


class EncoderLayer(nn.Module):
    """Transformer encoder layer with smolgen and layer dropout as per:
    https://arxiv.org/abs/2609.05275
    """
    def __init__(
            self,
            hidden_size: int,
            intermediate_size: int,
            num_heads: int,
            compressed_dim: int,
            smolgen_dim: int,
            gen_dim: int,
            n_layers: int,
            **kwargs):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads

        self.mha = MHA(
            hidden_size,
            num_heads,
            compressed_dim,
            smolgen_dim,
            gen_dim,
            **kwargs
        )
        self.ffn = FFN(hidden_size, intermediate_size)

        self.n_layers = n_layers

    def forward(
            self,
            x: torch.Tensor,
            shared_gen: nn.Module,
            **kwargs) -> torch.Tensor:

        return self.ffn(self.mha(x, shared_gen, **kwargs))

class OutputAttnRes(nn.Module):
    def __init__(self, hidden_size: int, **kwargs):
        super().__init__()

        self.query = nn.Parameter(torch.randn(hidden_size) * 0.02)
        self.k_norm = nn.RMSNorm(hidden_size)

    def forward(self, outs: list[torch.Tensor]):
        v = torch.stack(outs, dim=0)
        k = self.k_norm(v)

        logits = torch.einsum('d, n b t d -> n b t', self.query, k)
        weights = F.softmax(logits, dim=0)
        return torch.einsum('n b t, n b t d -> b t d', weights, v)


class CFCEncoder(Encoder):
    """ChessFormer encoder backbone with smolgen and layer dropout
    """
    def __init__(self, config: CFEncoderConfig, **kwargs):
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
                    **kwargs
                )
                for _ in range(config.num_layers)
            ]
        )

        self.shared_gen = nn.Linear(config.gen_dim, 4096)

        self.latent_norm = nn.RMSNorm(config.hidden_size)

        self.history_embed = nn.Linear(13*7, config.compressed_dim)
        self.legal_embeds = nn.Linear(64, config.compressed_dim)
        self.attacks_embeds = nn.Linear(64, config.compressed_dim)

        self.attn_res = OutputAttnRes(hidden_size=config.hidden_size)

    def forward(self, x: torch.Tensor, **kwargs) -> EncoderOutput:
        history = kwargs.get('history')
        if history is None:
            # One zero token represents missing history because Smolgen averages it.
            history = x.new_zeros((x.size(0), 1, self.history_embed.in_features))
        kwargs['history'] = self.history_embed(history)
        kwargs['legal'] = self.legal_embeds(kwargs['legal'])
        kwargs['attacks'] = self.attacks_embeds(kwargs['attacks'])

        outs = []

        for layer in self.layers:
            x = layer(
                x,
                self.shared_gen,
                **kwargs
            )
            outs.append(x)

        x = self.attn_res(outs)

        x = self.latent_norm(x)

        return self._pack_output(x)
