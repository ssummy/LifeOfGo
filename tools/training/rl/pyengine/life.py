"""Batched Life generation over the 8 Moore neighbors (port of ``life.ts``)."""

from __future__ import annotations

from typing import Optional

import torch

from .board import Tables, pad_cells


def life_generation(board: torch.Tensor, tables: Tables) -> torch.Tensor:
    """One team-specific Life generation of ``[B, N]`` uint8 boards.

    An empty point becomes black (white) when exactly 3 neighbors are black (white) and
    the other color does not also have exactly 3. A stone survives when it has 2 or 3
    friendly neighbors and at most 3 neighbors in total. Edge points have fewer neighbors.
    """
    nb = pad_cells(board)[:, tables.moore]  # [B, N, 8]
    black = (nb == 1).sum(dim=2)
    white = (nb == 2).sum(dim=2)
    empty = board == 0
    born_black = empty & (black == 3) & (white != 3)
    born_white = empty & (white == 3) & (black != 3)
    friendly = torch.where(board == 1, black, white)
    survive = (board != 0) & ((friendly == 2) | (friendly == 3)) & ((black + white) <= 3)
    out = torch.zeros_like(board)
    out = torch.where(born_black, torch.ones_like(board), out)
    out = torch.where(born_white, torch.full_like(board, 2), out)
    out = torch.where(survive, board, out)
    return out


def life_where(board: torch.Tensor, tables: Tables, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Apply one generation to the games where ``mask`` ([B] bool) is true, copy the rest."""
    nxt = life_generation(board, tables)
    if mask is None:
        return nxt
    return torch.where(mask.unsqueeze(1), nxt, board)
