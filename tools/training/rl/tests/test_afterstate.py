"""Afterstate generation and value network against the afterstate golden vectors (CPU and CUDA)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

from afterstate import (
    NO_CANDIDATE,
    AfterstateValueNet,
    afterstates,
    candidate_sets,
    encode_afterstates,
    with_pass,
)
from pyengine.board import BLACK, WHITE, GameBatch

WINNERS = {1: "black", 2: "white", 3: "draw"}


def _batch(cases: list[dict], size: int, life: int, device: torch.device) -> GameBatch:
    board = torch.tensor([[int(c) for c in v["board"]] for v in cases], dtype=torch.uint8, device=device)
    to_move = torch.tensor([BLACK if v["toMove"] == "black" else WHITE for v in cases], dtype=torch.uint8, device=device)
    turn = torch.tensor([v["turnNumber"] for v in cases], dtype=torch.int32, device=device)
    passes = torch.tensor([v["consecutivePasses"] for v in cases], dtype=torch.int32, device=device)
    return GameBatch.from_boards(
        board, size=size, to_move=to_move, turn=turn, passes=passes, life_activation_turn=life
    )


@pytest.mark.parametrize("size", [9, 19])
def test_golden_candidates_and_afterstates(golden, device, size):
    g = golden("afterstate")
    cases = [c for c in g["cases"] if c["size"] == size]
    assert len(cases) >= 5
    batch = _batch(cases, size, g["lifeActivationTurn"], device)
    n = size * size
    radius, cap = cases[0]["radius"], cases[0]["cap"]
    cands = candidate_sets(batch, radius, cap)
    for i, c in enumerate(cases):
        got = [int(x) for x in cands[i].tolist() if x != NO_CANDIDATE]
        assert got == c["candidates"], f"candidates, case {i}"

    after = afterstates(batch, with_pass(cands, n))
    k = cap + 1
    bits, scalars = encode_afterstates(after, packed=True)
    expanded = encode_afterstates(after).cpu().numpy()
    bits = bits.cpu().numpy()
    scalars = scalars.cpu().numpy()
    for i, c in enumerate(cases):
        ids = c["candidates"] + [n]
        assert len(ids) == len(c["afterstates"])
        for j, want in enumerate(c["afterstates"]):
            row = i * k + j
            assert bool(after.legal[i, j]) == want["legal"]
            assert bool(after.terminal[i, j]) == want["terminal"]
            assert (ids[j] == n and want["action"] == -1) or ids[j] == want["action"]
            assert bits[row].tobytes() == bytes.fromhex(want["packed"]["bits"]), f"bits {i}/{j}"
            wsc = np.asarray(want["packed"]["scalars"], dtype=np.float32)
            assert scalars[row].tobytes() == wsc.tobytes(), f"scalars {i}/{j}"
            sha = hashlib.sha256(expanded[row].astype("<f4").tobytes()).hexdigest()
            assert sha == want["expandedSha256"], f"expanded {i}/{j}"
            if want["terminal"]:
                assert WINNERS[int(after.winner[i, j])] == want["result"]["winner"]
                assert float(after.mover_result[i, j]) in (-1.0, 0.0, 1.0)
            else:
                assert int(after.winner[i, j]) == 0


def test_empty_board_candidate_and_padding():
    batch = GameBatch.new(2, 9)
    cands = candidate_sets(batch, 2, 5)
    assert cands.shape == (2, 5)
    assert cands[0].tolist() == [40, -1, -1, -1, -1]
    after = afterstates(batch, with_pass(cands, 81))
    assert after.legal[0].tolist() == [True, False, False, False, False, True]
    assert int(after.batch.turn[0]) == 2 and int(batch.turn[0]) == 1  # input untouched


def test_value_net_range_shape_and_limits():
    net = AfterstateValueNet().eval()
    x = torch.randn(3, 9, 81) * 5
    v = net(x)
    assert v.shape == (3,) and bool((v.abs() <= 1).all())
    assert torch.allclose(v, net(x.view(3, 9, 9, 9)))
    assert [layer["kind"] for layer in net.layer_specs()] == ["stem", "res-block", "res-block", "value-head"]
    assert net.hidden == 32 and net.channels == 16 and net.blocks_count == 2
    assert not any("policy" in name for name, _ in net.named_parameters())
    for kwargs in ({"blocks": 5}, {"channels": 33}, {"hidden": 65}):
        with pytest.raises(ValueError):
            AfterstateValueNet(**kwargs)
