import torch
import torch.nn as nn

from ..config import ModelConfig
from ..utils import ChessConstants
from .embedding import Embedding
from .encoders import EncoderOutput, build_encoder
from .heads import PolicyHead, ValueHead
from .init import init_weights
from .loss import PolicyLoss, ValueLoss


class LoopedChessModel(nn.Module):
    """Shared PV heads applied to each retained pass of a looped encoder."""
    def __init__(
            self,
            config: ModelConfig,
            loops: int,
            loops_losses: int,
            label_smoothing: float = 0.05):
        super().__init__()
        if (
            type(loops) is not int
            or type(loops_losses) is not int
            or not 1 <= loops_losses <= loops
        ):
            raise ValueError('Expected integer loop counts with 1 <= loops_losses <= loops')
        if config.encoder_name != 'looped':
            raise ValueError('LoopedChessModel requires model.encoder_name to be looped')

        self.config = config
        self.loops = loops
        self.loops_losses = loops_losses
        self.embedding = Embedding(
            config.input_size,
            config.hidden_size,
            config.intermediate_size,
        )
        self.encoder = build_encoder(config.encoder_name, config=config.encoder_config)
        self.policy_head = PolicyHead(
            hidden_size=config.hidden_size,
            loss_fn=PolicyLoss(label_smoothing=label_smoothing),
        )
        self.value_head = ValueHead(hidden_size=config.hidden_size, loss_fn=ValueLoss())
        init_weights(self, n_layers=config.encoder_config.num_layers)

    def _encode(
            self,
            x: torch.Tensor,
            loops_losses: int,
            *,
            loops: int | None = None,
            **kwargs) -> list[torch.Tensor]:
        if loops is None:
            loops = self.loops
        elif type(loops) is not int or loops < 1:
            raise ValueError(f'Expected a positive integer loop count, got {loops!r}')
        x = self.embedding(x, legal=kwargs.get('legal'))
        return self.encoder(x, loops=loops, loops_losses=loops_losses, **kwargs)

    def embed(self, x: torch.Tensor, *, loops: int | None = None, **kwargs) -> EncoderOutput:
        """Return the final pass for the PV evaluators.

        ``loops`` optionally overrides the configured loop count at inference
        (test-time compute); only the final pass is returned.
        """
        squares = self._encode(x, loops_losses=1, loops=loops, **kwargs)[-1]
        return EncoderOutput(squares_embeddings=squares, cls_embedding=squares.mean(dim=1))

    def forward(
            self,
            x: torch.Tensor,
            target: dict[str, torch.Tensor],
            **kwargs) -> list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]]:
        """Return (logits, losses) for each retained pass in execution order."""
        latents = self._encode(x, loops_losses=self.loops_losses, **kwargs)
        return [self.heads_out(latent, target) for latent in latents]

    def heads_out(
            self,
            x: torch.Tensor,
            target: dict[str, torch.Tensor],
            ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        policy_indices = target.get('valid_policy_indices')
        value_indices = target.get('valid_value_indices')
        policy_embeddings = x if policy_indices is None else torch.index_select(x, 0, policy_indices)
        value_embeddings = x if value_indices is None else torch.index_select(x, 0, value_indices)
        zero_loss = x[:0].sum()

        policy_targets = target['policy']
        if policy_targets.shape[0] > 0:
            policy_out = self.policy_head(
                policy_embeddings, policy_targets, target.get('legal_move_mask'),
            )
            policy_logits, policy_loss = policy_out.logits, policy_out.loss
        else:
            policy_logits = x.new_empty((0, ChessConstants.NUM_POLICY_CLASSES))
            policy_loss = zero_loss

        value_loss = qvalue_loss = zero_loss
        if value_embeddings.shape[0] > 0:
            value_out = self.value_head(value_embeddings, target.get('value'), target.get('qvalue'))
            value_logits = value_out.logits
            if value_out.loss is not None:
                value_loss = value_out.loss
            if value_out.qvalue_loss is not None:
                qvalue_loss = value_out.qvalue_loss
        else:
            value_logits = x.new_empty((0, 3))

        logits = {'policy': policy_logits, 'value': value_logits}
        losses = {'policy': policy_loss, 'value': value_loss, 'qvalue': qvalue_loss}
        return logits, losses
