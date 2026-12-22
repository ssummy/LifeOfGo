"""Area scoring and legal masks against the golden cases and games (CPU and CUDA)."""

from __future__ import annotations

import os
from collections import defaultdict

import pytest
import torch

from pyengine import rules
from pyengine.board import GameBatch, get_tables
from pyengine.legal import is_legal_lazy, legal_mask_full
from pyengine.rules import PASS, PLACE, RESIGN, apply_actions
from pyengine.score import (
    WINNER_BLACK,
    WINNER_DRAW,
    WINNER_WHITE,
    area_score,
    area_winner,
)

_KIND = {"place": PLACE, "pass": PASS, "resign": RESIGN}
_TEAM = {"black": 1, "white": 2}
_WINNER = {"black": WINNER_BLACK, "white": WINNER_WHITE, "draw": WINNER_DRAW}


def _boards(strings, device):
    return torch.tensor([[int(c) for c in s] for s in strings], dtype=torch.uint8, device=device)


def _batch(initials, size, komi, lat, device, history=None) -> GameBatch:
    return GameBatch.from_boards(
        _boards([i["board"] for i in initials], device),
        size=size,
        to_move=torch.tensor([_TEAM[i["toMove"]] for i in initials], dtype=torch.uint8, device=device),
        turn=torch.tensor([i["turnNumber"] for i in initials], dtype=torch.int32, device=device),
        passes=torch.tensor([i["consecutivePasses"] for i in initials], dtype=torch.int32, device=device),
        history=history,
        komi=komi,
        life_activation_turn=lat,
    )


def _points(row: torch.Tensor) -> list[int]:
    return [int(i) for i in torch.nonzero(row).flatten().tolist()]


def _apply(batch: GameBatch, actions, device) -> None:
    b = batch.batch
    kind = torch.zeros(b, dtype=torch.long)
    point = torch.zeros(b, dtype=torch.long)
    active = torch.zeros(b, dtype=torch.bool)
    for g, a in enumerate(actions):
        if a is not None:
            active[g] = True
            kind[g] = _KIND[a["type"]]
            point[g] = a.get("point", 0)
    apply_actions(batch, kind.to(device), point.to(device), active=active.to(device))


# ---------------------------------------------------------------- legal masks


def test_legal_masks_match_golden_cases(golden, device):
    groups = defaultdict(list)
    for case in golden("cases"):
        c = case["config"]
        groups[(c["size"], c["komi"], c["lifeActivationTurn"])].append(case)
    checked = 0
    for (size, komi, lat), cases in groups.items():
        initials = [{k: c[k] for k in ("board", "toMove", "turnNumber", "consecutivePasses")} for c in cases]
        batch = _batch(initials, size, komi, lat, device, history=[c["positionKeys"] for c in cases])
        for i in range(max(len(c["steps"]) for c in cases)):
            mask = legal_mask_full(batch).cpu()
            for g, c in enumerate(cases):
                if i < len(c["steps"]):
                    assert _points(mask[g]) == c["steps"][i]["legalMoves"], f"{c['name']} step {i}"
                    checked += 1
            _apply(batch, [c["steps"][i]["action"] if i < len(c["steps"]) else None for c in cases], device)
    assert checked >= len(golden("cases"))


# Plies between full-mask checks of the golden games. CUDA checks every ply. On the CPU a
# 19x19 mask over all golden games costs seconds, so a stride keeps the run short; set
# GL_FULL_LEGAL=1 to check every ply on the CPU too.
_CPU_STRIDE = {9: 1, 13: 4, 19: 10}


def _mask_stride(device, size) -> int:
    if device.type == "cuda" or os.environ.get("GL_FULL_LEGAL") == "1":
        return 1
    return _CPU_STRIDE[size]


@pytest.mark.parametrize("size", [9, 13, 19])
def test_legal_masks_and_scores_match_golden_games(golden, device, size):
    games = [g for g in golden("games") if g["config"]["size"] == size]
    komi = games[0]["config"]["komi"]
    lat = games[0]["config"]["lifeActivationTurn"]
    batch = _batch([g["initial"] for g in games], size, komi, lat, device)
    stride = _mask_stride(device, size)
    depth = max(len(g["plies"]) for g in games)
    checked = 0
    for i in range(depth + 1):
        # Always check the last ply (end states and finished games) in addition to the stride.
        if i % stride == 0 or i == depth:
            mask = legal_mask_full(batch).cpu()
            for g, game in enumerate(games):
                want = game["initial"] if i == 0 else (game["plies"][i - 1] if i - 1 < len(game["plies"]) else None)
                if want is not None:
                    assert _points(mask[g]) == want["legalMoves"], f"{game['name']} ply {i}"
                    checked += 1
        if i < depth:
            _apply(batch, [g["plies"][i]["action"] if i < len(g["plies"]) else None for g in games], device)
    assert checked >= 2 * len(games)
    final_boards = [(g["plies"][-1] if g["plies"] else g["initial"])["board"] for g in games]
    score = area_score(_boards(final_boards, device), get_tables(size, device), komi)
    for g, game in enumerate(games):
        fs = game["finalScore"]
        tag = game["name"]
        assert int(score.black_stones[g]) == fs["black"]["stones"], tag
        assert int(score.white_stones[g]) == fs["white"]["stones"], tag
        assert int(score.black_area[g]) == fs["black"]["area"], tag
        assert int(score.white_area[g]) == fs["white"]["area"], tag
        assert float(score.black_total[g]) == fs["black"]["total"], tag
        assert float(score.white_total[g]) == fs["white"]["total"], tag
        assert int(score.winner[g]) == _WINNER[fs["winner"]], tag
        if game.get("result") and game["result"]["reason"] == "passes":
            assert int(batch.winner[g]) == _WINNER[game["result"]["winner"]], tag


def test_lazy_legality_equals_full_mask(golden, device):
    games = [g for g in golden("games") if g["config"]["size"] == 9][:20]
    cfg = games[0]["config"]
    batch = _batch([g["initial"] for g in games], 9, cfg["komi"], cfg["lifeActivationTurn"], device)
    depth = max(len(g["plies"]) for g in games)
    for i in range(min(depth, 40)):
        _apply(batch, [g["plies"][i]["action"] if i < len(g["plies"]) else None for g in games], device)
    full = legal_mask_full(batch)
    before = (batch.board.clone(), batch.turn.clone(), batch.n_hist.clone())
    for p in range(81):
        lazy = is_legal_lazy(batch, torch.full((batch.batch,), p, dtype=torch.long, device=device))
        assert torch.equal(lazy, full[:, p]), f"point {p}"
    assert is_legal_lazy(batch, torch.full((batch.batch,), -1, device=device)).any().item() is False
    assert is_legal_lazy(batch, torch.full((batch.batch,), 81, device=device)).any().item() is False
    assert torch.equal(batch.board, before[0]) and torch.equal(batch.turn, before[1])
    assert torch.equal(batch.n_hist, before[2])
    # The chunk size does not change the result.
    assert torch.equal(legal_mask_full(batch, chunk=7), full)


def test_finished_game_has_no_legal_moves(device):
    batch = GameBatch.new(2, size=9, device=device)
    z = torch.zeros(2, dtype=torch.long, device=device)
    apply_actions(batch, torch.tensor([PASS, PASS], device=device), z)
    apply_actions(batch, torch.tensor([PASS, RESIGN], device=device), z)
    assert batch.status.tolist() == [1, 1]
    assert not legal_mask_full(batch).any()
    assert int(legal_mask_full(GameBatch.new(1, size=9, device=device)).sum()) == 81


# ---------------------------------------------------------------- scoring


def test_neutral_regions_and_komi(device):
    # 9x9 with a black wall on row 1 and a white wall on row 7: row 0 is black area, row 8 is
    # white area, and rows 2 to 6 form one region bordering both colors (neutral).
    cells = [0] * 81
    for x in range(9):
        cells[9 + x] = 1
        cells[63 + x] = 2
    board = torch.tensor([cells], dtype=torch.uint8, device=device)
    s = area_score(board, get_tables(9, device), 6.5)
    # Row 0 (9 points) is black only, row 8 (9 points) is white only, rows 2 to 6 (45) touch both.
    assert int(s.black_stones[0]) == 9 and int(s.white_stones[0]) == 9
    assert int(s.black_area[0]) == 9 and int(s.white_area[0]) == 9
    assert float(s.black_total[0]) == 18.0 and float(s.white_total[0]) == 24.5
    assert int(s.winner[0]) == WINNER_WHITE


def test_empty_board_and_draw(device):
    tables = get_tables(9, device)
    empty = torch.zeros((1, 81), dtype=torch.uint8, device=device)
    s = area_score(empty, tables, 0.0)
    assert int(s.black_area[0]) == 0 and int(s.white_area[0]) == 0 and int(s.winner[0]) == WINNER_DRAW
    assert int(area_winner(empty, tables, 6.5)[0]) == WINNER_WHITE
    one = empty.clone()
    one[0, 0] = 1
    assert int(area_score(one, tables, 0.0).black_area[0]) == 80
    assert int(area_winner(one, tables, 0.0)[0]) == WINNER_BLACK


def test_rules_still_exports_winner_helpers():
    assert rules.area_winner is area_winner
    assert (rules.WINNER_NONE, rules.WINNER_BLACK, rules.WINNER_WHITE, rules.WINNER_DRAW) == (0, 1, 2, 3)
