import torch
import torch.nn as nn
import torch.nn.functional as F


def mask_policy_logits(logits: torch.Tensor, legal_move_mask: torch.Tensor) -> torch.Tensor:
    """Exclude illegal moves from softmax, keeping terminal rows finite."""
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    masked_logits = logits.masked_fill(~legal_move_mask, float('-inf'))
    return masked_logits.masked_fill_(~legal_move_mask.any(dim=-1, keepdim=True), 0.0)


class PolicyLoss(nn.Module):
    """Cross-entropy with label smoothing over the legal moves in each row."""
    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
            self,
            logits: torch.Tensor,
            target: torch.Tensor,
            legal_move_mask: torch.Tensor | None = None,
            ) -> torch.Tensor:
        if legal_move_mask is None:
            return self.ce(logits, target)

        legal_counts = legal_move_mask.sum(dim=-1)
        log_probs = F.log_softmax(mask_policy_logits(logits, legal_move_mask), dim=-1)
        log_probs = log_probs.masked_fill(~legal_move_mask, 0.0)
        if target.ndim == logits.ndim:
            legal_target = target.masked_fill(~legal_move_mask, 0.0)
            loss = -(legal_target * log_probs).sum(dim=-1)
            valid = legal_counts > 0
        else:
            ignored = target == self.ce.ignore_index
            target_indices = target.masked_fill(ignored, 0).unsqueeze(-1)
            loss = -log_probs.gather(-1, target_indices).squeeze(-1)
            valid = legal_move_mask.gather(-1, target_indices).squeeze(-1) & ~ignored

        if self.ce.label_smoothing:
            uniform_loss = -log_probs.sum(dim=-1) / legal_counts.clamp_min(1)
            loss = loss.lerp(uniform_loss.to(loss.dtype), self.ce.label_smoothing)
        return loss.masked_fill(~valid, 0.0).sum() / valid.sum().clamp_min(1)


class ValueLoss(nn.Module):
    """Combined value loss over a single shared softmax.

    Given the raw value-head logits (B, 3) interpreted as (win, draw, loss):
    - 'value': cross-entropy against the WDL target (soft 3-vector, or class
      indices for classification-style heads),
    - 'qvalue': MAE between the q target and the predicted w - l, i.e.
      probs[..., 0] - probs[..., -1].

    forward(logits, value_target=None, qvalue_target=None) -> dict[str, Tensor]
    Both targets must be row-aligned with `logits`. Missing/empty targets are
    simply omitted from the returned dict. Computation is done in float32 for
    stability under bf16 autocast.
    """
    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
            self,
            logits: torch.Tensor,
            value_target: torch.Tensor = None,
            qvalue_target: torch.Tensor = None,
            ) -> dict[str, torch.Tensor]:
        has_value = value_target is not None and value_target.shape[0] > 0
        has_qvalue = qvalue_target is not None and qvalue_target.shape[0] > 0
        if not (has_value or has_qvalue):
            return {}

        probs = F.softmax(logits.float(), dim=-1)

        losses = {}
        if has_value:
            # keep class-index (long) targets as-is; cast soft targets to float32
            value_target = value_target if not torch.is_floating_point(value_target) \
                else value_target.float()
            losses['value'] = self.ce(logits.float(), value_target)
        if has_qvalue:
            q_pred = probs[..., 0] - probs[..., -1]
            losses['qvalue'] = F.l1_loss(q_pred, qvalue_target.float().reshape(-1))
        return losses
