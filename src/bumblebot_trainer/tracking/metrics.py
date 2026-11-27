import torch


@torch.no_grad()
def binary_f1_stats(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    predictions = logits > 0
    targets = targets > 0.5

    tp = (predictions & targets).sum(dtype=torch.float32)
    fp = (predictions & ~targets).sum(dtype=torch.float32)
    fn = (~predictions & targets).sum(dtype=torch.float32)
    return torch.stack([tp, fp, fn])

@torch.no_grad()
def binary_f1_from_stats(stats: torch.Tensor) -> torch.Tensor:
    tp, fp, fn = stats.unbind()
    denom = 2.0 * tp + fp + fn
    return torch.where(
        denom > 0,
        (2.0 * tp) / denom,
        torch.ones((), device=stats.device, dtype=torch.float32)
    )

def binary_f1(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Standard f1 score
    """
    return binary_f1_from_stats(binary_f1_stats(logits, targets)).item()

@torch.no_grad()
def multiclass_confusion_matrix(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    predictions = torch.argmax(logits, dim=-1).reshape(-1)
    targets = targets.reshape(-1)
    num_classes = logits.shape[-1]

    flat_indices = targets * num_classes + predictions
    return torch.bincount(
        flat_indices,
        minlength=num_classes * num_classes
    ).reshape(num_classes, num_classes).to(dtype=torch.float32)

@torch.no_grad()
def multiclass_f1_from_confusion_matrix(confusion_matrix: torch.Tensor) -> torch.Tensor:
    tp = confusion_matrix.diag()
    fp = confusion_matrix.sum(dim=0) - tp
    fn = confusion_matrix.sum(dim=1) - tp

    denom = 2.0 * tp + fp + fn
    f1_scores = torch.where(
        denom > 0,
        (2.0 * tp) / denom,
        torch.zeros_like(denom)
    )
    return f1_scores.mean()

def multiclass_f1(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Macro-averaged f1 score
    """
    return multiclass_f1_from_confusion_matrix(multiclass_confusion_matrix(logits, targets)).item()

def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Standard accuracy
    """
    with torch.no_grad():
        predictions = torch.argmax(logits, dim=-1)
        correct = (predictions == targets).sum().float()
        total = targets.numel()
        accuracy = correct / total
    return accuracy.item()

def _target_classes(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if targets.shape == logits.shape:
        return targets.argmax(dim=-1)

    if targets.ndim == logits.ndim and targets.shape[-1] == 1:
        targets = targets.squeeze(-1)

    return targets.long()

@torch.no_grad()
def accuracy_stats(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Top-1 accuracy statistics for soft (probability) or class-id targets.
    Returns a [correct, total] tensor that can be accumulated across steps.
    """
    targets = _target_classes(logits, targets)
    predictions = logits.argmax(dim=-1)
    correct = (predictions == targets).sum()
    total = torch.tensor(targets.numel(), device=logits.device, dtype=torch.long)
    return torch.stack([correct, total])

@torch.no_grad()
def topk_accuracy_stats(
        logits: torch.Tensor,
        targets: torch.Tensor,
        k: int = 3) -> torch.Tensor:
    """Top-k accuracy statistics for soft (probability) or class-id targets.
    Returns a [correct, total] tensor that can be accumulated across steps.
    """
    targets = _target_classes(logits, targets).unsqueeze(-1)
    correct = (logits.topk(k, dim=-1).indices == targets).any(dim=-1).sum()
    total = torch.tensor(targets.numel(), device=logits.device, dtype=torch.long)
    return torch.stack([correct, total])


@torch.no_grad()
def policy_accuracy_rows(
        logits: torch.Tensor,
        targets: torch.Tensor,
        legal_move_mask: torch.Tensor | None = None,
        *,
        k: int = 3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return top-1 hits, top-k hits and eligibility for each position."""
    if legal_move_mask is not None:
        logits = logits.masked_fill(~legal_move_mask, float('-inf'))
        if targets.shape == logits.shape:
            if not targets.is_floating_point():
                targets = targets.float()
            targets = targets.masked_fill(~legal_move_mask, float('-inf'))

    target_moves = _target_classes(logits, targets).unsqueeze(-1)
    predictions = logits.argmax(dim=-1, keepdim=True)
    topk_predictions = logits.topk(min(k, logits.shape[-1]), dim=-1).indices
    correct = predictions == target_moves
    topk_correct = topk_predictions == target_moves

    if legal_move_mask is None:
        valid = torch.ones_like(correct.squeeze(-1))
    else:
        valid = legal_move_mask.any(dim=-1)
        correct &= legal_move_mask.gather(-1, predictions)
        topk_correct &= legal_move_mask.gather(-1, topk_predictions)

    return correct.squeeze(-1), topk_correct.any(dim=-1), valid


@torch.no_grad()
def policy_accuracy_stats(
        logits: torch.Tensor,
        targets: torch.Tensor,
        legal_move_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Return [correct, total] counts for top-1 and top-3."""
    correct, top3_correct, valid = policy_accuracy_rows(logits, targets, legal_move_mask)
    total = valid.sum()
    return torch.stack((correct.sum(), total, top3_correct.sum(), total)).view(2, 2)


@torch.no_grad()
def accuracy_from_stats(stats: torch.Tensor) -> torch.Tensor:
    correct, total = stats.unbind()
    total = total.clamp(min=1)
    return correct.float() / total.float()

@torch.no_grad()
def mae_stats(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean absolute error statistics. Returns an [error_sum, count] tensor
    that can be accumulated across steps.
    """
    error = (predictions - targets).abs().sum()
    count = torch.tensor(targets.numel(), device=targets.device, dtype=torch.long)
    return torch.stack([error, count])

@torch.no_grad()
def mae_from_stats(stats: torch.Tensor) -> torch.Tensor:
    error, count = stats.unbind()
    count = count.clamp(min=1)
    return error.float() / count.float()
