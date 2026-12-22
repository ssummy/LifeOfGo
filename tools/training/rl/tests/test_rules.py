"""Batched ``apply_actions`` reproduces the golden cases and games exactly (CPU and CUDA)."""

from __future__ import annotations

from collections import defaultdict

import pytest
import torch

from pyengine.board import GameBatch
from pyengine.rules import (
    GAME_OVER,
    INACTIVE,
    OCCUPIED,
    OK,
    PASS,
    PLACE,
    REASON_NAMES,
    RESIGN,
    WINNER_BLACK,
    WINNER_DRAW,
    WINNER_NONE,
    WINNER_WHITE,
    apply_actions,
)

_TEAM = {"black": 1, "white": 2}
_WINNER = {"black": WINNER_BLACK, "white": WINNER_WHITE, "draw": WINNER_DRAW}
_KIND = {"place": PLACE, "pass": PASS, "resign": RESIGN}


def _board_str(row: torch.Tensor) -> str:
    return "".join(str(int(c)) for c in row.tolist())


def _mask_points(row: torch.Tensor) -> list[int]:
    return [int(i) for i in torch.nonzero(row).flatten().tolist()]


def _make_batch(scripts, size, komi, lat, device) -> GameBatch:
    boards = torch.tensor([[int(c) for c in s["initial"]["board"]] for s in scripts], dtype=torch.uint8, device=device)
    init = [s["initial"] for s in scripts]
    return GameBatch.from_boards(
        boards,
        size=size,
        to_move=torch.tensor([_TEAM[i["toMove"]] for i in init], dtype=torch.uint8, device=device),
        turn=torch.tensor([i["turnNumber"] for i in init], dtype=torch.int32, device=device),
        passes=torch.tensor([i["consecutivePasses"] for i in init], dtype=torch.int32, device=device),
        history=[s.get("history") for s in scripts] if scripts[0].get("history") is not None else None,
        komi=komi,
        life_activation_turn=lat,
    )


def _step(batch: GameBatch, actions, expected, device, where: str):
    """Apply ``actions[g]`` (or skip when None) to the batch and compare with ``expected[g]``."""
    b = batch.batch
    kind = torch.zeros(b, dtype=torch.long)
    point = torch.zeros(b, dtype=torch.long)
    active = torch.zeros(b, dtype=torch.bool)
    for g, a in enumerate(actions):
        if a is None:
            continue
        active[g] = True
        kind[g] = _KIND[a["type"]]
        point[g] = a.get("point", 0)
    res = apply_actions(batch, kind.to(device), point.to(device), active=active.to(device))
    ok, reason = res.ok.cpu(), res.reason.cpu()
    for g, want in enumerate(expected):
        if actions[g] is None:
            assert int(reason[g]) == INACTIVE, f"{where} game {g}: inactive game must report INACTIVE"
            continue
        tag = f"{where} game {g}"
        assert bool(ok[g]) == want["ok"], f"{tag}: ok, reason {REASON_NAMES[int(reason[g])]}"
        if not want["ok"]:
            assert REASON_NAMES[int(reason[g])] == want["reason"], f"{tag}: reason"
            continue
        assert _board_str(batch.board[g]) == want["board"], f"{tag}: board"
        assert int(batch.to_move[g]) == _TEAM[want["toMove"]], f"{tag}: toMove"
        assert int(batch.turn[g]) == want["turnNumber"], f"{tag}: turnNumber"
        assert int(batch.passes[g]) == want["consecutivePasses"], f"{tag}: passes"
        assert (int(batch.status[g]) == 1) == (want["status"] == "ended"), f"{tag}: status"
        if want["status"] == "ended":
            assert int(batch.winner[g]) == _WINNER[want["result"]["winner"]], f"{tag}: winner"
        else:
            assert int(batch.winner[g]) == WINNER_NONE, f"{tag}: winner of a running game"
        trace = want.get("trace")
        if trace is not None:
            assert _mask_points(res.removed_by_go[g].cpu()) == sorted(trace["removedByGo"]), f"{tag}: removedByGo"
            assert _mask_points(res.died[g].cpu()) == sorted(trace["died"]), f"{tag}: died"
            assert _mask_points(res.born[g].cpu()) == sorted(trace["born"]), f"{tag}: born"
            assert _mask_points(res.removed_after_life[g].cpu()) == sorted(
                trace["removedByGoAfterLife"]
            ), f"{tag}: removedByGoAfterLife"


def _run_cases(golden, device):
    groups = defaultdict(list)
    for case in golden("cases"):
        c = case["config"]
        groups[(c["size"], c["komi"], c["lifeActivationTurn"])].append(case)
    for (size, komi, lat), cases in groups.items():
        scripts = [
            {
                "initial": {k: c[k] for k in ("board", "toMove", "turnNumber", "consecutivePasses")},
                "history": c["positionKeys"],
            }
            for c in cases
        ]
        batch = _make_batch(scripts, size, komi, lat, device)
        for i in range(max(len(c["steps"]) for c in cases)):
            acts = [c["steps"][i]["action"] if i < len(c["steps"]) else None for c in cases]
            want = [c["steps"][i]["result"] if i < len(c["steps"]) else None for c in cases]
            _step(batch, acts, want, device, f"cases size {size} komi {komi} lat {lat} step {i}")


def _run_games(golden, device, size):
    games = [g for g in golden("games") if g["config"]["size"] == size]
    komi = games[0]["config"]["komi"]
    lat = games[0]["config"]["lifeActivationTurn"]
    scripts = [{"initial": g["initial"]} for g in games]
    batch = _make_batch(scripts, size, komi, lat, device)
    for i in range(max(len(g["plies"]) for g in games)):
        live = [g for g in games if i < len(g["plies"])]
        # Rejected proposals first (they must not change the game), then the played action.
        for j in range(max(len(g["plies"][i]["rejected"]) if i < len(g["plies"]) else 0 for g in games)):
            acts = [
                g["plies"][i]["rejected"][j]["action"]
                if i < len(g["plies"]) and j < len(g["plies"][i]["rejected"])
                else None
                for g in games
            ]
            want = [
                {"ok": False, "reason": g["plies"][i]["rejected"][j]["reason"]}
                if acts[k] is not None
                else None
                for k, g in enumerate(games)
            ]
            _step(batch, acts, want, device, f"games size {size} ply {i} rejected {j}")
        acts = [g["plies"][i]["action"] if i < len(g["plies"]) else None for g in games]
        want = [
            {"ok": True, **{k: g["plies"][i][k] for k in ("board", "toMove", "turnNumber", "consecutivePasses", "status")}}
            if i < len(g["plies"])
            else None
            for g in games
        ]
        for k, g in enumerate(games):
            if want[k] is not None and want[k]["status"] == "ended":
                want[k]["result"] = g["result"]
        assert live
        _step(batch, acts, want, device, f"games size {size} ply {i}")


def test_golden_cases_batched(golden, device):
    _run_cases(golden, device)


@pytest.mark.parametrize("size", [9, 13, 19])
def test_golden_games_batched(golden, device, size):
    _run_games(golden, device, size)


def test_dry_run_and_inactive_leave_the_batch_unchanged(device):
    batch = GameBatch.new(3, size=9, device=device)
    before = (batch.board.clone(), batch.turn.clone(), batch.n_hist.clone(), batch.hash_table.clone())
    kind = torch.tensor([PLACE, PLACE, PLACE], device=device)
    point = torch.tensor([40, 41, 42], device=device)
    res = apply_actions(batch, kind, point, dry_run=True)
    assert res.ok.all() and int(res.board[0, 40]) == 1
    res = apply_actions(batch, kind, point, active=torch.tensor([False, True, False], device=device))
    assert res.ok.tolist() == [False, True, False]
    assert int(res.reason[0]) == INACTIVE
    assert int(batch.board[0].sum()) == 0 and int(batch.board[1, 41]) == 1 and int(batch.turn[1]) == 2
    assert torch.equal(batch.hash_table[0], before[3][0]) and int(batch.n_hist[0]) == 1
    # Occupied point and play after resign are rejected with their reasons.
    res = apply_actions(batch, torch.tensor([PLACE] * 3, device=device), torch.tensor([40, 41, 42], device=device))
    assert [int(r) for r in res.reason] == [OK, OCCUPIED, OK]
    apply_actions(batch, torch.tensor([RESIGN] * 3, device=device), torch.zeros(3, dtype=torch.long, device=device))
    assert batch.status.tolist() == [1, 1, 1]
    # Black has moved once in every game, so white resigns and black wins.
    assert batch.winner.tolist() == [WINNER_BLACK] * 3
    res = apply_actions(batch, torch.tensor([PASS] * 3, device=device), torch.zeros(3, dtype=torch.long, device=device))
    assert [int(r) for r in res.reason] == [GAME_OVER] * 3
