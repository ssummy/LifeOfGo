"""Batched self-play (task 13.5): validity against the reference engine, batch independence,
reproducibility, maxTurns scoring, rewards and phase times."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from batched_selfplay import Mulberry32, derive_seed, run, sample_dtype
from config import validate_config
from model import PolicyValueNet
from phase_times import PhaseTimes
from pyengine import reference as ref
from pyengine.encode import encode_packed_tensors

SIZE = 9


def make_cfg(default_config, **over):
    raw = {
        "seed": 7,
        "game": {"size": SIZE, "lifeActivationTurn": 12},
        "maxTurns": 40,
        "passMinTurn": 10,
        "selfPlay": {
            "gamesPerIteration": 6,
            "gameBatchWidth": 3,
            "tempEarly": 1.0,
            "tempMoves": 8,
            "tempLate": 0.5,
            "resampleLimit": over.pop("resampleLimit", 8),
        },
        "network": {"channels": 8, "blocks": 1},
    }
    raw["maxTurns"] = over.pop("maxTurns", raw["maxTurns"])
    raw["passMinTurn"] = over.pop("passMinTurn", raw["passMinTurn"])
    raw["openings"] = {"plyRange": [1, min(30, raw["maxTurns"] - 1)]}
    return validate_config(raw, game_defaults=default_config)


def make_net(pass_bias: float | None = None) -> PolicyValueNet:
    torch.manual_seed(3)
    net = PolicyValueNet(channels=8, blocks=1)
    if pass_bias is not None:
        with torch.no_grad():
            net.pass_fc.bias.fill_(pass_bias)
    return net


def by_game(result):
    """Samples split per game index."""
    out, start = {}, 0
    for g, n in zip(result.game_ids, result.game_lengths):
        out[int(g)] = result.samples[start : start + int(n)]
        start += int(n)
    return out


def replay_on_reference(cfg, samples, winners_code):
    """Replays one game on the reference engine; checks every record. Returns plies."""
    game = cfg["game"]
    state = ref.new_game(game)
    for i, rec in enumerate(samples):
        assert state.status == "playing"
        board = torch.tensor([state.board], dtype=torch.uint8)
        to_move = torch.tensor([1 if state.to_move == "black" else 2], dtype=torch.uint8)
        bits, scal = encode_packed_tensors(
            board, to_move, torch.tensor([state.turn_number]), torch.tensor([state.consecutive_passes]),
            game["size"], game["lifeActivationTurn"],
        )
        assert np.array_equal(rec["bits"], bits.reshape(-1).numpy())
        assert np.array_equal(rec["scalars"], scal.reshape(-1).numpy())
        assert int(rec["flags"]) == (1 if state.turn_number >= cfg["passMinTurn"] else 0)
        assert rec["temperature"] == np.float32(
            cfg["selfPlay"]["tempEarly"] if i < cfg["selfPlay"]["tempMoves"] else cfg["selfPlay"]["tempLate"]
        )
        n = game["size"] ** 2
        a = int(rec["action"])
        action = {"type": "pass"} if a == n else {"type": "place", "point": a}
        out = ref.apply_action(state, action)
        assert out["ok"], f"ply {i}: engine rejected {action}: {out.get('reason')}"
        if a == n and state.turn_number < cfg["passMinTurn"]:
            assert ref.legal_moves(state) == []  # a pass before passMinTurn only when nothing is legal
        mover = state.to_move
        state = out["state"]
        want = {1: "black", 2: "white", 3: "draw"}[int(winners_code)]
        _ = mover, want
    if state.status == "ended":
        winner = state.result["winner"]
    else:
        assert state.turn_number >= cfg["maxTurns"]  # truncated: scored with the area score
        winner = ref.score_area(state.board, state.config)["winner"]
    assert {1: "black", 2: "white", 3: "draw"}[int(winners_code)] == winner
    # Rewards for the side to move at each position.
    state = ref.new_game(game)
    for rec in samples:
        n = game["size"] ** 2
        a = int(rec["action"])
        expected = 0 if winner == "draw" else (1 if winner == state.to_move else -1)
        assert int(rec["reward"]) == expected
        state = ref.apply_action(state, {"type": "pass"} if a == n else {"type": "place", "point": a})["state"]
    return len(samples)


def test_seed_and_stream_match_typescript():
    assert derive_seed(1, 2, 3) == 1826267708
    assert derive_seed(4294967295, 0, 17) == 3605731710
    rng = Mulberry32(derive_seed(1, 2, 3))
    got = [rng.next() for _ in range(3)]
    assert got == pytest.approx([0.3403512150980532, 0.20623701391741633, 0.6605657960753888], abs=0)


@pytest.mark.parametrize("limit", [8, 1])
@pytest.mark.parametrize("mode", ["refill", "drain"])
def test_samples_replay_on_reference_engine(default_config, mode, limit):
    cfg = make_cfg(default_config, resampleLimit=limit)
    res = run(make_net(), cfg, 7, 0, device="cpu", mode=mode)
    assert res.games == 6 and res.samples.dtype == sample_dtype(SIZE)
    assert res.positions == int(res.game_lengths.sum()) == len(res.samples)
    assert 0 < res.occupancy <= 1
    assert res.black_wins + res.white_wins + res.draws == 6
    games = by_game(res)
    assert sorted(games) == list(range(6))
    for g, samples in games.items():
        replay_on_reference(cfg, samples, res.game_winners[list(res.game_ids).index(g)])


def test_games_ended_by_passes_and_max_turns(default_config):
    cfg = make_cfg(default_config, passMinTurn=0)
    res = run(make_net(pass_bias=20.0), cfg, 7, 0, device="cpu")
    assert res.truncated == 0 and set(res.game_lengths.tolist()) == {2}
    for g, samples in by_game(res).items():
        replay_on_reference(cfg, samples, res.game_winners[list(res.game_ids).index(g)])

    cfg = make_cfg(default_config, passMinTurn=12, maxTurns=12)
    res = run(make_net(), cfg, 7, 0, device="cpu")
    assert res.truncated == 6 and set(res.game_lengths.tolist()) == {11}
    assert not (res.samples["action"] == SIZE * SIZE).any()  # no pass before passMinTurn


def test_game_independent_of_batch_composition(default_config):
    cfg = make_cfg(default_config)
    net = make_net()
    full = by_game(run(net, cfg, 7, 2, device="cpu", mode="refill"))
    narrow = dict(cfg, selfPlay=dict(cfg["selfPlay"], gameBatchWidth=2))
    other = by_game(run(net, narrow, 7, 2, device="cpu", mode="refill"))
    drained = by_game(run(net, cfg, 7, 2, device="cpu", mode="drain"))
    tail = by_game(run(net, narrow, 7, 2, device="cpu", first_game=4, num_games=2))
    for g in range(6):
        assert full[g].tobytes() == other[g].tobytes() == drained[g].tobytes()
    for g in (4, 5):
        assert tail[g].tobytes() == full[g].tobytes()


def test_reproducible_and_seed_dependent(default_config):
    cfg = make_cfg(default_config)
    net = make_net()
    a = run(net, cfg, 7, 1, device="cpu").samples
    b = run(net, cfg, 7, 1, device="cpu").samples
    c = run(net, cfg, 8, 1, device="cpu").samples
    assert a.tobytes() == b.tobytes()
    assert a.tobytes() != c.tobytes()


def test_phase_times_recorded_and_net_mode_restored(default_config):
    cfg = make_cfg(default_config)
    net = make_net()
    net.train()
    pt = PhaseTimes("cpu")
    run(net, cfg, 7, 0, device="cpu", phase_times=pt)
    assert net.training
    d = pt.as_dict()
    assert d["inferenceSeconds"] > 0 and d["engineSeconds"] > 0 and d["replaySeconds"] > 0
    assert d["trainSeconds"] == 0
    assert 0 < pt.inference_fraction() < 1
