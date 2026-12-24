"""Afterstate value network and afterstate generation for the lookahead RL Bot (design section 11).

- :class:`AfterstateValueNet`: the policy-value network without the policy head. Stem, residual
  blocks and a value head (global mean and max, hidden layer, tanh). The output is the expected
  result for the player to move in the afterstate, in [-1, 1]. Candidate score = ``-value``.
- :func:`candidate_sets`: tensor port of ``evoCandidates`` (``packages/learned/src/players/evoMove.ts``)
  with the same candidates in the same order.
- :func:`afterstates`: applies up to ``B x K`` candidates with the Python_Engine.
- :func:`encode_afterstates`: the ``enc-v1`` encoding of the resulting states.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from model import BN_EPS, MAX_BLOCKS, MAX_CHANNELS, MAX_VALUE_HIDDEN, STEM_INPUT_PLANES, ResBlock
from pyengine.board import GameBatch, STATUS_ENDED, pad_cells
from pyengine.encode import encode_packed, expand_packed
from pyengine.rules import PASS, PLACE, apply_actions
from pyengine.score import WINNER_BLACK, WINNER_DRAW, WINNER_WHITE

# Candidate id conventions: a point index in 0..N-1, ``N`` for pass, ``NO_CANDIDATE`` for padding.
NO_CANDIDATE = -1


class AfterstateValueNet(nn.Module):
    """Input ``[B, 9, N]`` or ``[B, 9, S, S]``; returns the value ``[B]`` in [-1, 1] (tanh)."""

    def __init__(self, channels: int = 16, blocks: int = 2, hidden: int = 32) -> None:
        super().__init__()
        if not 1 <= channels <= MAX_CHANNELS:
            raise ValueError(f"channels must be in 1..{MAX_CHANNELS}, got {channels}")
        if not 0 <= blocks <= MAX_BLOCKS:
            raise ValueError(f"blocks must be in 0..{MAX_BLOCKS}, got {blocks}")
        if not 1 <= hidden <= MAX_VALUE_HIDDEN:
            raise ValueError(f"hidden must be in 1..{MAX_VALUE_HIDDEN}, got {hidden}")
        self.channels = channels
        self.blocks_count = blocks
        self.hidden = hidden
        self.stem = nn.Conv2d(STEM_INPUT_PLANES, channels, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels, eps=BN_EPS)
        self.blocks = nn.ModuleList(ResBlock(channels) for _ in range(blocks))
        self.value_fc1 = nn.Linear(2 * channels, hidden)
        self.value_fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            side = int(round(x.shape[2] ** 0.5))
            x = x.reshape(x.shape[0], x.shape[1], side, side)
        t = torch.relu(self.stem_bn(self.stem(x)))
        for block in self.blocks:
            t = block(t)
        mean = t.mean(dim=(2, 3))
        mx = t.amax(dim=(2, 3))
        h = torch.relu(self.value_fc1(torch.cat([mean, mx], dim=1)))
        return torch.tanh(self.value_fc2(h)).squeeze(1)

    def layer_specs(self) -> list[dict]:
        """Manifest ``layers`` list: stem, residual blocks, value head (no policy head)."""
        c = self.channels
        layers: list[dict] = [{"kind": "stem", "kernel": 3, "in": STEM_INPUT_PLANES, "out": c}]
        layers += [{"kind": "res-block", "kernel": 3, "channels": c} for _ in range(self.blocks_count)]
        layers.append({"kind": "value-head", "in": c, "hidden": self.hidden})
        return layers


# ---------------------------------------------------------------- candidate sets

_SORT_P = 512  # > MAX_POINTS (361), so the index fits the low bits of the sort key
_SORT_D = 1024  # > the largest doubled squared distance to the center (648 for 19x19)
_INF = 1 << 60


def _center_d2x4(size: int, device: torch.device) -> torch.Tensor:
    """``4 * squared distance to the board center`` per point, an exact integer ordering key."""
    idx = torch.arange(size * size, device=device, dtype=torch.int64)
    x2 = 2 * (idx % size) - (size - 1)
    y2 = 2 * (idx // size) - (size - 1)
    return x2 * x2 + y2 * y2


def candidate_sets(batch: GameBatch, radius: int, k: int) -> torch.Tensor:
    """Candidate points per game, ``[B, K]`` int64, padded with ``NO_CANDIDATE`` (-1).

    Port of ``evoCandidates``: empty points within Chebyshev ``radius`` of any stone, ranked by
    occupied Moore neighbors (descending), distance to the center (ascending), then index, cut at
    ``k``. A game without stones gets the single empty point nearest the center. Pass is not
    included (use :func:`with_pass`).
    """
    board = batch.board
    b, n = board.shape
    size = batch.size
    dev = board.device
    occupied = board != 0
    empty = ~occupied
    any_stone = occupied.any(dim=1, keepdim=True)

    near = F.max_pool2d(
        occupied.to(torch.float32).view(b, 1, size, size), 2 * radius + 1, stride=1, padding=radius
    ).view(b, n) > 0
    occ = pad_cells(occupied.to(torch.int64))[:, batch.tables.moore].sum(dim=2)  # [B, N]
    d2 = _center_d2x4(size, dev).unsqueeze(0)
    p = torch.arange(n, device=dev, dtype=torch.int64).unsqueeze(0)

    key = ((8 - occ) * _SORT_D + d2) * _SORT_P + p
    key_empty_board = d2 * _SORT_P + p
    key = torch.where(any_stone, key, key_empty_board)
    valid = torch.where(any_stone, empty & near, empty)
    key = torch.where(valid, key, torch.full_like(key, _INF))

    take = min(k, n)
    top = torch.sort(key, dim=1).values[:, :take]
    out = torch.where(top < _INF, top & (_SORT_P - 1), torch.full_like(top, NO_CANDIDATE))
    # Without stones only the center point is a candidate.
    first_only = ~any_stone & (torch.arange(take, device=dev).unsqueeze(0) >= 1)
    out = torch.where(first_only, torch.full_like(out, NO_CANDIDATE), out)
    if take < k:
        pad = torch.full((b, k - take), NO_CANDIDATE, dtype=torch.int64, device=dev)
        out = torch.cat([out, pad], dim=1)
    return out


def with_pass(cands: torch.Tensor, n: int) -> torch.Tensor:
    """Append the pass candidate (id ``n``) as the last column."""
    col = torch.full((cands.shape[0], 1), n, dtype=cands.dtype, device=cands.device)
    return torch.cat([cands, col], dim=1)


# ---------------------------------------------------------------- afterstates


@dataclass
class Afterstates:
    """Result of applying ``[B, K]`` candidates. Row ``g * K + j`` is game ``g``, candidate ``j``."""

    batch: GameBatch  # B * K states after the action (unchanged where not legal)
    cands: torch.Tensor  # [B, K] int64
    legal: torch.Tensor  # [B, K] bool, a real candidate that the Engine accepted
    terminal: torch.Tensor  # [B, K] bool, legal and the game ended
    winner: torch.Tensor  # [B, K] uint8, winner code of terminal afterstates, else 0
    mover_result: torch.Tensor  # [B, K] float32, +1 / 0 / -1 for the mover, 0 where not terminal


def _expand_batch(batch: GameBatch, k: int) -> GameBatch:
    idx = torch.arange(batch.batch, device=batch.device).repeat_interleave(k)
    return GameBatch(
        size=batch.size,
        board=batch.board[idx],
        to_move=batch.to_move[idx],
        turn=batch.turn[idx],
        passes=batch.passes[idx],
        status=batch.status[idx],
        winner=batch.winner[idx],
        hash_table=batch.hash_table[idx],
        n_hist=batch.n_hist[idx],
        komi=batch.komi,
        life_activation_turn=batch.life_activation_turn,
    )


def afterstates(batch: GameBatch, cands: torch.Tensor) -> Afterstates:
    """Apply every candidate of every game with the Python_Engine. ``batch`` is not modified.

    ``cands`` is ``[B, K]``: a point, ``N`` for pass, or ``NO_CANDIDATE`` for padding.
    """
    b, k = cands.shape
    n = batch.board.shape[1]
    cands = cands.to(batch.device).long()
    flat = cands.reshape(-1)
    valid = flat != NO_CANDIDATE
    work = _expand_batch(batch, k)
    is_pass = flat == n
    kind = torch.where(is_pass, torch.full_like(flat, PASS), torch.full_like(flat, PLACE))
    point = torch.where(valid & ~is_pass, flat, torch.zeros_like(flat))
    result = apply_actions(work, kind, point, active=valid)
    legal = (result.ok & valid).view(b, k)
    terminal = legal & (work.status == STATUS_ENDED).view(b, k)
    winner = torch.where(terminal, work.winner.view(b, k), torch.zeros_like(work.winner.view(b, k)))
    mover = batch.to_move.view(b, 1).expand(b, k)
    won = ((winner == WINNER_BLACK) & (mover == 1)) | ((winner == WINNER_WHITE) & (mover == 2))
    drew = winner == WINNER_DRAW
    mover_result = torch.where(
        terminal,
        torch.where(won, torch.ones(b, k, device=batch.device), torch.where(drew, 0.0, -1.0)),
        torch.zeros(b, k, device=batch.device),
    ).to(torch.float32)
    return Afterstates(work, cands, legal, terminal, winner, mover_result)


def encode_afterstates(
    after: Afterstates, index: torch.Tensor | None = None, *, packed: bool = False
):
    """``enc-v1`` encoding of the afterstates, relative to the player to move in each.

    Without ``index`` all ``B * K`` rows are encoded. ``index`` (int64 or bool mask over the flat
    rows) selects a subset, so illegal and terminal slots can be left out of the forward pass.
    Returns the expanded ``[M, 9, N]`` float32 tensor, or ``(bits, scalars)`` if ``packed``.
    """
    sub = after.batch
    if index is not None:
        if index.dtype == torch.bool:
            index = index.nonzero(as_tuple=True)[0]
        sub = GameBatch(
            size=sub.size,
            board=sub.board[index],
            to_move=sub.to_move[index],
            turn=sub.turn[index],
            passes=sub.passes[index],
            status=sub.status[index],
            winner=sub.winner[index],
            hash_table=sub.hash_table[index][:, :1],
            n_hist=torch.ones_like(sub.n_hist[index]),
            komi=sub.komi,
            life_activation_turn=sub.life_activation_turn,
        )
    bits, scalars = encode_packed(sub)
    if packed:
        return bits, scalars
    return expand_packed(bits, scalars, sub.size)
