"""Batched area scoring: port of ``scoreArea`` from ``score.ts`` (design section 8.1).

All stones count as alive. An empty region belongs to a color only if every stone that
borders it has that color; regions bordering both colors, or no stones, belong to nobody.
White receives komi. Equal totals are a draw.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .board import BLACK, WHITE, Tables, pad_cells
from .groups import label_components

# Winner codes (``GameBatch.winner``).
WINNER_NONE, WINNER_BLACK, WINNER_WHITE, WINNER_DRAW = 0, 1, 2, 3


@dataclass
class AreaScore:
    """Per-game score components for ``[B, N]`` boards."""

    black_stones: torch.Tensor  # [B] int64
    white_stones: torch.Tensor  # [B] int64
    black_area: torch.Tensor  # [B] int64, empty points owned by black
    white_area: torch.Tensor  # [B] int64, empty points owned by white
    black_total: torch.Tensor  # [B] float64
    white_total: torch.Tensor  # [B] float64, includes komi
    winner: torch.Tensor  # [B] uint8 (``WINNER_BLACK``, ``WINNER_WHITE`` or ``WINNER_DRAW``)


def area_score(board: torch.Tensor, tables: Tables, komi: float) -> AreaScore:
    """Area score of ``[B, N]`` boards (stones plus single-color empty regions)."""
    n = tables.n
    b = board.shape[0]
    empty = board == 0
    labels = label_components(torch.zeros_like(board), empty, tables)
    nb = pad_cells(board)[:, tables.orth]  # [B, N, 4]
    touches_black = ((nb == BLACK).any(dim=2) & empty).long()
    touches_white = ((nb == WHITE).any(dim=2) & empty).long()
    tb = torch.zeros((b, n + 1), dtype=torch.long, device=board.device)
    tw = torch.zeros((b, n + 1), dtype=torch.long, device=board.device)
    tb.scatter_add_(1, labels, touches_black)
    tw.scatter_add_(1, labels, touches_white)
    black_only = empty & (tb.gather(1, labels) > 0) & (tw.gather(1, labels) == 0)
    white_only = empty & (tw.gather(1, labels) > 0) & (tb.gather(1, labels) == 0)
    black_stones = (board == BLACK).sum(dim=1)
    white_stones = (board == WHITE).sum(dim=1)
    black_area = black_only.sum(dim=1)
    white_area = white_only.sum(dim=1)
    bt = (black_stones + black_area).double()
    wt = (white_stones + white_area).double() + komi
    winner = torch.full((b,), WINNER_DRAW, dtype=torch.uint8, device=board.device)
    winner = torch.where(bt > wt, torch.full_like(winner, WINNER_BLACK), winner)
    winner = torch.where(wt > bt, torch.full_like(winner, WINNER_WHITE), winner)
    return AreaScore(black_stones, white_stones, black_area, white_area, bt, wt, winner)


def area_winner(board: torch.Tensor, tables: Tables, komi: float) -> torch.Tensor:
    """Winner code of ``[B, N]`` boards by area scoring."""
    return area_score(board, tables, komi).winner
