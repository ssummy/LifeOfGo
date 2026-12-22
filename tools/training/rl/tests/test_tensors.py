"""Tensor board, group and Life code checked against reference.py and the golden files."""

from __future__ import annotations

import random

import pytest
import torch
from hypothesis import given, strategies as st

from pyengine import reference as ref
from pyengine.board import (
    BLACK,
    WHITE,
    GameBatch,
    get_tables,
    get_zobrist,
    hash_boards,
    xor_reduce,
)
from pyengine.groups import analyze_groups, label_groups
from pyengine.life import life_generation, life_where


def _to_tensor(boards, device):
    return torch.tensor([[int(c) for c in b] for b in boards], dtype=torch.uint8, device=device)


def _golden_boards(golden, per_size_limit=60):
    """Boards (as digit strings) from golden cases and game plies, grouped by size."""
    out: dict[int, list[str]] = {9: [], 13: [], 19: []}
    for case in golden("cases"):
        size = case["config"]["size"]
        out[size].append(case["board"])
        for step in case["steps"]:
            if step["result"]["ok"]:
                out[size].append(step["result"]["board"])
    for game in golden("games"):
        size = game["config"]["size"]
        for i, ply in enumerate(game["plies"]):
            if i % 7 == 0:
                out[size].append(ply["board"])
    return {s: boards[:: max(1, len(boards) // per_size_limit)] for s, boards in out.items()}


def _check_groups(boards, size, device):
    tables = get_tables(size, device)
    info = analyze_groups(_to_tensor(boards, device), tables)
    labels, sizes, libs = info.labels.cpu(), info.size.cpu(), info.liberties.cpu()
    n = size * size
    for g, bstr in enumerate(boards):
        board = [int(c) for c in bstr]
        groups = ref.find_all_groups(board, size)
        seen = set()
        for grp in groups:
            low = min(grp["stones"])
            for p in grp["stones"]:
                seen.add(p)
                assert labels[g, p] == low, f"label {bstr}"
                assert sizes[g, p] == len(grp["stones"]), f"size {bstr}"
                assert libs[g, p] == len(grp["liberties"]), f"liberties {bstr}"
        for p in range(n):
            if p not in seen:
                assert labels[g, p] == n and sizes[g, p] == 0 and libs[g, p] == 0


# ---------------------------------------------------------------- neighbor tables


@pytest.mark.parametrize("size", [9, 13, 19])
def test_neighbor_tables_match_reference(size, device):
    tables = get_tables(size, device)
    orth_ref, moore_ref = ref.neighbor_tables(size)
    n = size * size
    orth, moore = tables.orth.cpu().tolist(), tables.moore.cpu().tolist()
    for p in range(n):
        assert sorted(q for q in orth[p] if q != n) == sorted(orth_ref[p])
        assert sorted(q for q in moore[p] if q != n) == sorted(moore_ref[p])


# ---------------------------------------------------------------- Zobrist and GameBatch


def test_zobrist_keys_are_fixed_and_distinct(device):
    a = get_zobrist(19, "cpu")
    b = get_zobrist(19, device)
    assert torch.equal(a.stone, b.stone.cpu()) and torch.equal(a.side, b.side.cpu())
    # Same point keeps its key across board sizes (keys are sliced from one stream).
    assert torch.equal(get_zobrist(9, "cpu").stone[:, :, 5], a.stone[:, :, 5])
    flat = a.stone[:, 1:, :].reshape(2, -1)
    assert len({tuple(c) for c in flat.t().tolist()}) == flat.shape[1]
    assert (a.stone[:, 0, :] == 0).all()


def test_xor_reduce_matches_python(device):
    rng = random.Random(1)
    for n in (1, 2, 3, 81, 361):
        vals = [[rng.randrange(-(2**63), 2**63) for _ in range(n)] for _ in range(3)]
        got = xor_reduce(torch.tensor(vals, dtype=torch.int64, device=device), dim=1).cpu().tolist()
        for row, g in zip(vals, got):
            acc = 0
            for v in row:
                acc ^= v
            assert g == acc


@given(st.lists(st.integers(0, 2), min_size=81, max_size=81), st.integers(0, 80), st.sampled_from([BLACK, WHITE]))
def test_hash_is_incremental_xor_of_stone_keys(cells, p, mover):
    keys = get_zobrist(9, "cpu")
    board = torch.tensor([cells], dtype=torch.uint8)
    to_move = torch.tensor([BLACK], dtype=torch.uint8)
    base = hash_boards(board, to_move, keys)[0]
    board2 = board.clone()
    board2[0, p] = mover
    changed = hash_boards(board2, to_move, keys)[0]
    expect = base ^ keys.stone[:, cells[p], p] ^ keys.stone[:, mover, p]
    assert torch.equal(changed, expect)
    white = hash_boards(board, torch.tensor([WHITE], dtype=torch.uint8), keys)[0]
    assert torch.equal(white, base ^ keys.side)


def test_game_batch_new_state(device):
    gb = GameBatch.new(4, 9, device=device, max_turns=50)
    assert gb.board.shape == (4, 81) and gb.board.dtype == torch.uint8
    assert gb.hash_table.shape == (4, 51, 2) and gb.hash_table.dtype == torch.int64
    assert (gb.to_move == BLACK).all() and (gb.turn == 1).all() and (gb.n_hist == 1).all()
    assert torch.equal(gb.hash_table[:, 0], gb.current_hash())
    assert gb.device.type == torch.device(device).type


def test_game_batch_history_matches_reference_keys():
    key = ref.position_key([0] * 81, "black")
    board = torch.zeros((1, 81), dtype=torch.uint8)
    gb = GameBatch.from_boards(board, size=9, history=[[key]])
    assert torch.equal(gb.hash_table[0, 0], gb.current_hash()[0])
    assert int(gb.n_hist[0]) == 1


# ---------------------------------------------------------------- groups


@pytest.mark.parametrize("size", [9, 13, 19])
def test_groups_match_reference_on_golden_boards(golden, size, device):
    boards = _golden_boards(golden)[size]
    assert boards
    _check_groups(boards, size, device)


@given(st.integers(0, 2**31), st.sampled_from([0.2, 0.5, 0.8]))
def test_groups_match_reference_on_random_boards(seed, density):
    rng = random.Random(seed)
    boards = [
        "".join(str(rng.choice((1, 2)) if rng.random() < density else 0) for _ in range(81))
        for _ in range(6)
    ]
    _check_groups(boards, 9, "cpu")


def test_snake_group_converges_within_cap(device):
    # One black serpentine through every other row of 19x19: the longest component shape.
    size = 19
    board = [0] * (size * size)
    for y in range(0, size, 2):
        for x in range(size):
            board[y * size + x] = 1
    for i, y in enumerate(range(1, size, 2)):
        board[y * size + (size - 1 if i % 2 == 0 else 0)] = 1
    tables = get_tables(size, device)
    t = torch.tensor([board], dtype=torch.uint8, device=device)
    n = size * size
    labels = label_groups(t, tables, max_iter=n + 1)[0].cpu().tolist()
    stones = [p for p in range(n) if board[p]]
    assert all(labels[p] == 0 for p in stones)
    _check_groups(["".join(map(str, board))], size, device)


# ---------------------------------------------------------------- Life


@pytest.mark.parametrize("size", [9, 13, 19])
def test_life_matches_reference_on_golden_boards(golden, size, device):
    boards = _golden_boards(golden)[size]
    got = life_generation(_to_tensor(boards, device), get_tables(size, device)).cpu().tolist()
    for bstr, row in zip(boards, got):
        assert row == ref.life_generation([int(c) for c in bstr], size), bstr


@given(st.integers(0, 2**31))
def test_life_matches_reference_on_random_boards(seed):
    rng = random.Random(seed)
    boards = ["".join(str(rng.choice((0, 0, 1, 2))) for _ in range(81)) for _ in range(8)]
    got = life_generation(_to_tensor(boards, "cpu"), get_tables(9, "cpu")).tolist()
    for bstr, row in zip(boards, got):
        assert row == ref.life_generation([int(c) for c in bstr], 9)


def test_life_where_only_changes_masked_games():
    boards = ["0" * 36 + "111" + "0" * 42, "0" * 36 + "111" + "0" * 42]
    t = _to_tensor(boards, "cpu")
    out = life_where(t, get_tables(9, "cpu"), torch.tensor([True, False]))
    assert torch.equal(out[1], t[1]) and not torch.equal(out[0], t[0])
    assert out[0].tolist() == ref.life_generation([int(c) for c in boards[0]], 9)


def test_cuda_report():
    # Informational: records whether CUDA exists; CUDA parametrization above skips without it.
    assert isinstance(torch.cuda.is_available(), bool)
