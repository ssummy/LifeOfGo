"""Batched turn resolution: port of ``applyAction`` from ``turn.ts`` (design section 8.1).

``apply_actions`` takes one action per game and resolves, in the order of the TypeScript
Engine: gate, place, step 2 capture, suicide, ``lifeAndCapture`` (Life generation, then
zero-liberty capture of the opponent of the mover, then of the mover), positional superko
against a 128-bit hash table, then commit (pass counter, turn, game end).

Only integer, boolean and (for the final score comparison) float64 tensors are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .board import (
    BLACK,
    STATUS_ENDED,
    STATUS_PLAYING,
    WHITE,
    GameBatch,
    Tables,
    hash_boards,
    pad_cells,
)
from .groups import analyze_groups
from .life import life_where
from .score import WINNER_BLACK, WINNER_DRAW, WINNER_NONE, WINNER_WHITE, area_winner

# Action kinds.
PLACE, PASS, RESIGN = 0, 1, 2

# Reason codes (``StepResult.reason``). 0 is accepted.
OK = 0
GAME_OVER = 1
OUT_OF_BOUNDS = 2
OCCUPIED = 3
SUICIDE = 4
REPETITION = 5
INACTIVE = 6  # game excluded by the ``active`` mask: untouched

REASON_NAMES = {
    OK: "ok",
    GAME_OVER: "game-over",
    OUT_OF_BOUNDS: "out-of-bounds",
    OCCUPIED: "occupied",
    SUICIDE: "suicide",
    REPETITION: "repetition",
    INACTIVE: "inactive",
}

# Winner codes (``GameBatch.winner``) and ``area_winner`` live in ``score.py``; the import
# above keeps them available from this module.


@dataclass
class StepResult:
    """Outcome of one batched step. Masks are meaningful only where ``ok`` is true."""

    ok: torch.Tensor  # [B] bool
    reason: torch.Tensor  # [B] int8
    board: torch.Tensor  # [B, N] uint8, board after the action (unchanged where not ok)
    removed_by_go: torch.Tensor  # [B, N] bool, step 2 captures
    died: torch.Tensor  # [B, N] bool, stones removed by Life
    born: torch.Tensor  # [B, N] bool, stones created by Life
    removed_after_life: torch.Tensor  # [B, N] bool, zero-liberty captures after Life


def _capture_zero_liberty(board: torch.Tensor, color: torch.Tensor, tables: Tables):
    """Remove every zero-liberty group of ``color`` ([B] uint8). Returns (board, removed)."""
    info = analyze_groups(board, tables)
    removed = (board == color.unsqueeze(1)) & (info.liberties == 0)
    return torch.where(removed, torch.zeros_like(board), board), removed


def _capture_adjacent_enemies(
    board: torch.Tensor, point: torch.Tensor, enemy: torch.Tensor, games: torch.Tensor, tables: Tables
):
    """Remove zero-liberty enemy groups orthogonally adjacent to ``point`` ([B] int64).

    Only games where ``games`` ([B] bool) is true are touched."""
    n = tables.n
    info = analyze_groups(board, tables)
    nbr = tables.orth[point]  # [B, 4]
    cell = pad_cells(board).gather(1, nbr)
    lib = pad_cells(info.liberties).gather(1, nbr)
    lab = pad_cells(info.labels, n).gather(1, nbr)
    dead = (cell == enemy.unsqueeze(1)) & (lib == 0) & games.unsqueeze(1)  # [B, 4]
    hit = (info.labels.unsqueeze(2) == lab.unsqueeze(1)) & dead.unsqueeze(1)  # [B, N, 4]
    removed = hit.any(dim=2) & (board != 0)
    return torch.where(removed, torch.zeros_like(board), board), removed


def apply_actions(
    batch: GameBatch,
    kind: torch.Tensor,
    point: torch.Tensor,
    *,
    active: torch.Tensor | None = None,
    dry_run: bool = False,
) -> StepResult:
    """Apply one action per game. Mutates ``batch`` in place unless ``dry_run``.

    ``kind`` is ``[B]`` (``PLACE``, ``PASS``, ``RESIGN``) and ``point`` is ``[B]`` (used for
    ``PLACE`` only). Games where ``active`` ([B] bool) is false are left untouched.
    A rejected action leaves its game unchanged.
    """
    dev = batch.device
    b, n = batch.board.shape
    tables = batch.tables
    kind = kind.to(dev).long()
    point = point.to(dev).long()
    act = torch.ones(b, dtype=torch.bool, device=dev) if active is None else active.to(dev)

    cur = batch.board
    mover = batch.to_move
    other = (3 - mover).to(torch.uint8)
    playing = batch.status == STATUS_PLAYING

    is_place = kind == PLACE
    is_pass = kind == PASS
    is_resign = kind == RESIGN
    in_bounds = (point >= 0) & (point < n)
    p = point.clamp(0, n - 1)
    oob = ~(is_place | is_pass | is_resign) | (is_place & ~in_bounds)
    occupied = is_place & in_bounds & (cur.gather(1, p.unsqueeze(1)).squeeze(1) != 0)

    # Gate: the rejection reason precedence follows turn.ts.
    pre_ok = act & playing & ~oob & ~occupied & (is_place | is_pass)

    # Place and step 2 capture (only meaningful where is_place and pre_ok).
    work = cur
    removed_go = torch.zeros((b, n), dtype=torch.bool, device=dev)
    place_now = pre_ok & is_place
    if bool(place_now.any()):
        stone = torch.zeros_like(cur).scatter(1, p.unsqueeze(1), mover.unsqueeze(1))
        work = torch.where(place_now.unsqueeze(1) & (stone != 0), stone, cur)
        work, removed_go = _capture_adjacent_enemies(work, p, other, place_now, tables)
        # Suicide: the placed stone's group must have a liberty after step 2.
        info = analyze_groups(work, tables)
        own_lib = info.liberties.gather(1, p.unsqueeze(1)).squeeze(1)
        suicide = place_now & (own_lib == 0)
    else:
        suicide = torch.zeros(b, dtype=torch.bool, device=dev)
    cand = pre_ok & ~suicide

    # Life and capture.
    life_mask = cand & (batch.turn >= batch.life_activation_turn)
    after_life = life_where(work, tables, life_mask)
    died = (work != 0) & (after_life == 0)
    born = (work == 0) & (after_life != 0)
    after_life, rem_opp = _capture_zero_liberty(after_life, other, tables)
    after_life, rem_own = _capture_zero_liberty(after_life, mover, tables)
    removed_after = rem_opp | rem_own
    final = torch.where(cand.unsqueeze(1), after_life, cur)

    # Positional superko, for placements only.
    new_hash = hash_boards(final, other, batch.zobrist)  # [B, 2]
    rows = batch.hash_table.shape[1]
    used = torch.arange(rows, device=dev).unsqueeze(0) < batch.n_hist.unsqueeze(1)
    seen = (batch.hash_table == new_hash.unsqueeze(1)).all(dim=2) & used
    repeat = is_place & cand & seen.any(dim=1)

    ok_play = cand & ~repeat
    resign_ok = act & playing & is_resign
    ok = ok_play | resign_ok

    reason = torch.full((b,), OK, dtype=torch.int8, device=dev)
    reason = torch.where(repeat, torch.full_like(reason, REPETITION), reason)
    reason = torch.where(suicide, torch.full_like(reason, SUICIDE), reason)
    reason = torch.where(occupied, torch.full_like(reason, OCCUPIED), reason)
    reason = torch.where(oob & ~is_resign, torch.full_like(reason, OUT_OF_BOUNDS), reason)
    reason = torch.where(~playing, torch.full_like(reason, GAME_OVER), reason)
    reason = torch.where(~act, torch.full_like(reason, INACTIVE), reason)

    keep = ok_play.unsqueeze(1)
    result = StepResult(
        ok=ok,
        reason=reason,
        board=torch.where(keep, final, cur),
        removed_by_go=removed_go & keep,
        died=died & keep & life_mask.unsqueeze(1),
        born=born & keep & life_mask.unsqueeze(1),
        removed_after_life=removed_after & keep,
    )
    if dry_run:
        return result

    # Commit.
    if bool(ok_play.any()):
        if int(batch.n_hist.max()) >= batch.hash_table.shape[1]:
            extra = torch.zeros((b, batch.hash_table.shape[1], 2), dtype=torch.int64, device=dev)
            batch.hash_table = torch.cat([batch.hash_table, extra], dim=1)
        row = batch.n_hist.long().clamp(max=batch.hash_table.shape[1] - 1)
        idx = row.view(b, 1, 1).expand(b, 1, 2)
        old = batch.hash_table.gather(1, idx)
        new = torch.where(ok_play.view(b, 1, 1), new_hash.unsqueeze(1), old)
        batch.hash_table.scatter_(1, idx, new)
        batch.n_hist = batch.n_hist + ok_play.to(torch.int32)
        batch.board = result.board
        batch.passes = torch.where(
            ok_play, torch.where(is_pass, batch.passes + 1, torch.zeros_like(batch.passes)), batch.passes
        )
        batch.turn = batch.turn + ok_play.to(torch.int32)
        batch.to_move = torch.where(ok_play, other, mover)
        finished = ok_play & (batch.passes >= 2)
        if bool(finished.any()):
            winner = area_winner(batch.board, tables, batch.komi)
            batch.status = torch.where(finished, torch.full_like(batch.status, STATUS_ENDED), batch.status)
            batch.winner = torch.where(finished, winner, batch.winner)
    if bool(resign_ok.any()):
        batch.status = torch.where(resign_ok, torch.full_like(batch.status, STATUS_ENDED), batch.status)
        batch.winner = torch.where(resign_ok, other, batch.winner)
    return result
