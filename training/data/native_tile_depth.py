"""Deterministic Stage-1 tile selection."""
import torch


def select_training_tiles(tile_masks, parent_frame_id, num_parents):
    """Select the eligible tile with the largest valid support for each parent view."""
    masks = torch.as_tensor(tile_masks)
    parents = parent_frame_id.tolist() if isinstance(parent_frame_id, torch.Tensor) else list(parent_frame_id)
    if (masks.ndim != 3 or masks.dtype != torch.bool or len(parents) != len(masks)
            or not isinstance(num_parents, int) or num_parents < 1):
        raise ValueError("invalid tile masks or parent ids")
    if any(not isinstance(parent, int) or parent < 0 or parent >= num_parents for parent in parents):
        raise ValueError("invalid parent frame id")
    counts = masks.flatten(1).sum(1).tolist()
    selected = []
    for parent in range(num_parents):
        candidates = [index for index, owner in enumerate(parents) if owner == parent and counts[index] >= 100]
        if not candidates:
            raise ValueError("each parent needs a tile with at least 100 valid pixels")
        selected.append(max(candidates, key=lambda index: counts[index]))
    return selected
