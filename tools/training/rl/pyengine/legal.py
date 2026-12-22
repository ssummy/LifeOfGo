"""Legal move masks (design section 8.1).

``legal_mask_full`` evaluates every point with the dry run of ``rules.apply_actions``, so it
accepts and rejects exactly what a real step does. ``is_legal_lazy`` evaluates one point per
game and is what self-play uses for the sampled point.
"""

from __future__ import annotations

import dataclasses

import torch

from .board import STATUS_PLAYING, GameBatch
from .rules import PLACE, apply_actions

DEFAULT_CHUNK = 32


def is_legal_lazy(batch: GameBatch, points: torch.Tensor) -> torch.Tensor:
    """``[B]`` bool: would placing at ``points[g]`` be accepted in game ``g``.

    Out-of-range points, occupied points and finished games are not legal. The batch is not changed.
    """
    kind = torch.full((batch.batch,), PLACE, dtype=torch.long, device=batch.device)
    res = apply_actions(batch, kind, points.to(batch.device).long(), dry_run=True)
    return res.ok


def _select(batch: GameBatch, games: torch.Tensor) -> GameBatch:
    """A batch whose row ``i`` is a copy of game ``games[i]``."""
    fields = {}
    for f in dataclasses.fields(batch):
        v = getattr(batch, f.name)
        fields[f.name] = v.index_select(0, games) if isinstance(v, torch.Tensor) else v
    return GameBatch(**fields)


def legal_mask_full(batch: GameBatch, chunk: int = DEFAULT_CHUNK) -> torch.Tensor:
    """``[B, N]`` bool: every point where a ``place`` action would be accepted.

    Occupied points and finished games are never legal, so only empty points of running
    games are evaluated, at most ``chunk`` points per game at a time (``chunk * B`` dry-run
    rows) to bound memory. The batch is not changed.
    """
    b, n = batch.board.shape
    dev = batch.device
    mask = torch.zeros((b, n), dtype=torch.bool, device=dev)
    candidates = (batch.board == 0) & (batch.status == STATUS_PLAYING).unsqueeze(1)
    pairs = torch.nonzero(candidates)  # [M, 2] (game, point), row-major
    rows = max(1, chunk) * b
    for start in range(0, pairs.shape[0], rows):
        part = pairs[start : start + rows]
        games, points = part[:, 0], part[:, 1]
        sub = _select(batch, games)
        kind = torch.full((games.numel(),), PLACE, dtype=torch.long, device=dev)
        res = apply_actions(sub, kind, points, dry_run=True)
        mask[games, points] = res.ok
    return mask
