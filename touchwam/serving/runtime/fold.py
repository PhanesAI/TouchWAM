"""Load-time folding of the TactileFlowBlock VA-read caps (lossless, eval-only).

``TactileFlowBlock.forward`` re-derives its capped VA-read tensors on every call: four
spectral caps (six repeated squarings of a Gram matrix each) and six vector-norm caps,
from weights that never change while serving. Folding computes those tensors once, with
the very functions and argument order ``forward`` uses (``capped_read_tensors``), and
the block then reads them instead. Outputs are bitwise identical to the unfolded block.

The folded tensors live in a plain attribute (never in ``state_dict``) and are ignored in
``train()`` mode, so a folded model cannot silently train against stale caps. Unfold before
changing weights; ``fold_tactile_caps`` refuses to run under autograd.
"""

from __future__ import annotations

import torch
from torch import nn


def _flow_blocks(model: nn.Module):
    from touchwam.models.architectures.touchwam.modules import TactileFlowBlock

    return [m for m in model.modules() if isinstance(m, TactileFlowBlock) and m.read_caps is not None]


def fold_tactile_caps(model: nn.Module) -> int:
    """Fold every capped TactileFlowBlock of ``model``; returns the number of folded blocks."""
    if model.training:
        raise ValueError("fold_tactile_caps is eval-only; call model.eval() first")
    blocks = _flow_blocks(model)
    with torch.no_grad():
        for block in blocks:
            block._folded_read_caps = {k: v.detach() for k, v in block.capped_read_tensors().items()}
    return len(blocks)


def unfold_tactile_caps(model: nn.Module) -> int:
    """Drop the folded tensors; the blocks recompute their caps per call again."""
    blocks = [b for b in _flow_blocks(model) if b._folded_read_caps is not None]
    for block in blocks:
        block._folded_read_caps = None
    return len(blocks)


def tactile_caps_folded(model: nn.Module) -> bool:
    blocks = _flow_blocks(model)
    return bool(blocks) and all(b._folded_read_caps is not None for b in blocks)


__all__ = ["fold_tactile_caps", "tactile_caps_folded", "unfold_tactile_caps"]
