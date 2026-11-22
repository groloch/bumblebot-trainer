import torch
import torch.nn as nn

from .heads import ValueHead
from .loss import ValueLoss


class PositionClassificationHeads(nn.Module):
    """Classification module to add to an encoder for expert routing.
    """
    ACTIVITY_CLASSES = ('strategical', 'tactical')
    EVALUATION_CLASSES = ('winning', 'drawing', 'losing')

    def __init__(self, hidden_size: int):
        super().__init__()
        self.activity_head = ValueHead(
            hidden_size,
            loss_fn=ValueLoss(),
            output_dim=2,
        )
        self.evaluation_head = ValueHead(
            hidden_size,
            loss_fn=ValueLoss(),
            output_dim=3,
        )

    def forward(self, embeddings: torch.Tensor, activity_target=None, evaluation_target=None):
        activity = self.activity_head(embeddings, activity_target)
        evaluation = self.evaluation_head(embeddings, evaluation_target)
        logits = {
            'activity': activity.logits,
            'evaluation': evaluation.logits,
        }
        losses = {
            'activity': activity.loss,
            'evaluation': evaluation.loss,
        }
        return logits, losses
