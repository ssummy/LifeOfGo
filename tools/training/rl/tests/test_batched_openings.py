"""Batched self-play from Opening_Positions (task 20.10, Requirements 22.19 to 22.27)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import batched_selfplay as bs
from batched_selfplay import choose_opening, run
from conftest import cuda_available, load_golden
from openings import canonical_body_sha256, load_library
from pyengine import reference as ref
from pyengine.encode import encode_packed_tensors
from test_batched_selfplay import SIZE, by_game, make_cfg, make_net

LAT = 12


def _moves_from_reference(game_cfg, plies: int, stride: int) -> list[int]:
    """Deterministic legal move list of ``plies`` actions that leaves the game in progress."""
    for extra in range(200):
        rng = np.random.RandomState(stride * 1000 + extra)
        state = ref.new_game(game_cfg)
        moves: list[int] = []
        for i in range(plies):
            legal = ref.legal_moves(state) if state.status == "playing" else []
            if not legal:
                break
            point = int(legal[int(rng.randint(len(legal)))])
            moves.append(point)
            state = ref.apply_action(state, {"type": "place", "point": point})["state"]
        if len(moves) == plies and state.status == "playing" and ref.legal_moves(state):
            return moves
    raise AssertionError("no opening found")


@pytest.fixture(scope="module")
def library(tmp_path_factory, default_config):
    cfg = make_cfg(default_config)
    game = cfg["game"]
    lists = [_moves_from_reference(game, 5, 7), _moves_from_reference(game, 14, 5), [40, -1], _moves_from_reference(game, 20, 3)]
    positions = [
        {"toMove": "black" if len(m) % 2 == 0 else "white", "ply": len(m), "agents": "proliferator-proliferator", "gameSeed": i, "moves": m}
        for i, m in enumerate(lists)
    ]
    black = sum(p["toMove"] == "black" for p in positions)
    lib = {
        "header": {
            "format": "glopen-v1",
            "engineVersion": "v1",
            "boardSize": SIZE,
            "perSide": 1,
            "gameConfig": {"komi": float(game["komi"]), "lifeActivationTurn": LAT_OF(game)},
            "counts": {"black": black, "white": len(positions) - black, "total": len(positions)},
            "bodySha256": canonical_body_sha256(positions),
        },
        "positions": positions,
    }
    path = tmp_path_factory.mktemp("lib") / "lib.json"
    path.write_text(json.dumps(lib), encoding="utf-8")
    states = load_library(path, {"engineVersion": "v1"}, {"plyRange": [1, 30]})
    return states, lists


def LAT_OF(game):
    return int(game["lifeActivationTurn"])


def test_choose_opening_matches_golden_grid():
    choices = load_golden("openings")["choices"]
    assert len(choices) > 100
    for c in choices:
        assert choose_opening(c["seed"], c["iteration"], c["gameIndex"], c["share"], c["count"]) == c["result"], c


def test_choose_opening_edges():
    assert choose_opening(1, 2, 3, 0.0, 10) is None
    assert choose_opening(1, 2, 3, 1.0, 0) is None
    assert 0 <= choose_opening(1, 2, 3, 1.0, 10) < 10
    assert bs.OPENING_TAG == 0x4F50454E


def test_share_zero_is_identical_to_no_openings(default_config, library):
    states, _ = library
    cfg = make_cfg(default_config)
    net = make_net()
    base = run(net, cfg, 7, 1, device="cpu")
    zero = run(net, cfg, 7, 1, device="cpu", openings=states, open_share=0.0)
    none = run(net, cfg, 7, 1, device="cpu", openings=None, open_share=0.5)
    assert base.samples.tobytes() == zero.samples.tobytes() == none.samples.tobytes()
    assert zero.opening_games == 0 and zero.mean_total_plies == base.mean_length


def test_opening_games_replay_on_reference(default_config, library):
    states, lists = library
    cfg = make_cfg(default_config)
    sp = cfg["selfPlay"]
    res = run(make_net(), cfg, 7, 2, device="cpu", openings=states, open_share=0.6, num_games=12)
    games = by_game(res)
    assert res.games == 12 and res.opening_games > 0 and res.opening_games < 12
    assert (res.game_total_plies <= cfg["maxTurns"]).all()
    for i, g in enumerate(res.game_ids):
        k = choose_opening(7, 2, int(g), 0.6, states.count)
        samples = games[int(g)]
        state = ref.new_game(cfg["game"])
        want_open = 0
        if k is not None:
            want_open = len(lists[int(states.source_index[k])])
            for a in lists[int(states.source_index[k])]:
                state = ref.apply_action(state, {"type": "pass"} if a < 0 else {"type": "place", "point": a})["state"]
        assert int(res.game_opening_plies[i]) == want_open
        assert len(samples) == int(res.game_total_plies[i]) - want_open  # no samples for opening plies
        for j, rec in enumerate(samples):
            board = torch.tensor([state.board], dtype=torch.uint8)
            to_move = torch.tensor([1 if state.to_move == "black" else 2], dtype=torch.uint8)
            bits, scal = encode_packed_tensors(
                board, to_move, torch.tensor([state.turn_number]), torch.tensor([state.consecutive_passes]),
                SIZE, cfg["game"]["lifeActivationTurn"],
            )
            assert np.array_equal(rec["bits"], bits.reshape(-1).numpy())
            assert np.array_equal(rec["scalars"], scal.reshape(-1).numpy())
            assert int(rec["flags"]) == (1 if state.turn_number >= cfg["passMinTurn"] else 0)
            # temperature counts network plies, the pass rule counts the Engine turn
            assert rec["temperature"] == np.float32(sp["tempEarly"] if j < sp["tempMoves"] else sp["tempLate"])
            a = int(rec["action"])
            out = ref.apply_action(state, {"type": "pass"} if a == SIZE * SIZE else {"type": "place", "point": a})
            assert out["ok"], (g, j, out)
            state = out["state"]


@pytest.mark.parametrize("mode", ["refill", "drain"])
def test_mixed_batches_do_not_depend_on_neighbours(default_config, library, mode):
    states, _ = library
    cfg = make_cfg(default_config)
    net = make_net()
    full = by_game(run(net, cfg, 7, 3, device="cpu", mode=mode, openings=states, open_share=0.5))
    narrow = dict(cfg, selfPlay=dict(cfg["selfPlay"], gameBatchWidth=2))
    other = by_game(run(net, narrow, 7, 3, device="cpu", mode="refill", openings=states, open_share=0.5))
    tail = by_game(run(net, narrow, 7, 3, device="cpu", first_game=4, num_games=2, openings=states, open_share=0.5))
    kinds = {choose_opening(7, 3, g, 0.5, states.count) is None for g in range(6)}
    assert kinds == {True, False}  # the batch mixes empty-board and opening games
    for g in range(6):
        assert full[g].tobytes() == other[g].tobytes()
    for g in (4, 5):
        assert tail[g].tobytes() == full[g].tobytes()


def test_max_turns_counts_opening_plies(default_config, library):
    states, _ = library
    cfg = make_cfg(default_config, maxTurns=24, passMinTurn=24)
    res = run(make_net(), cfg, 7, 0, device="cpu", openings=states, open_share=1.0, num_games=8)
    assert res.opening_games == 8
    assert (res.game_total_plies <= 24).all()
    assert (res.game_lengths == res.game_total_plies - res.game_opening_plies).all()
    # Games that run to maxTurns stop at Engine turn 24 (23 plies), counting the opening plies.
    assert res.truncated == int((res.game_total_plies == 23).sum()) > 0


def test_mismatched_cache_is_rejected(default_config, library):
    states, _ = library
    cfg = make_cfg(default_config, maxTurns=20)
    with pytest.raises(ValueError, match="maxTurns"):
        run(make_net(), cfg, 7, 0, device="cpu", openings=states, open_share=0.5)


@pytest.mark.skipif(not cuda_available(), reason="no CUDA")
def test_openings_run_on_cuda(default_config, library):
    states, _ = library
    cfg = make_cfg(default_config)
    net = make_net().to("cuda")
    res = run(net, cfg, 7, 0, device="cuda", openings=states, open_share=0.5)
    assert res.games == 6 and res.opening_games > 0
