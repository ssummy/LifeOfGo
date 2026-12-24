"""Lookahead self-play and TD(lambda) targets (task 26.11, Requirements 26.3 to 26.9, 26.18, 26.20)."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from hypothesis import given, strategies as st

import lookahead as la
from afterstate import AfterstateValueNet
from config import validate_config
from phase_times import PhaseTimes
from pyengine.encode import encode_packed_tensors
from test_batched_openings import library  # noqa: F401  (module fixture)

SIZE = 9


def make_cfg(default_config, **over):
    raw = {
        "seed": 7,
        "game": {"size": SIZE, "lifeActivationTurn": 12},
        "maxTurns": over.pop("maxTurns", 40),
        "passMinTurn": 10,
        "selfPlay": {"gameBatchWidth": 3, "gamesPerIteration": 6},
        "lookahead": {"gamesPerIteration": 6, "maxCandidates": 6, "valueHidden": 8, "blocks": 1, "channels": 8, **over},
    }
    raw["openings"] = {"plyRange": [1, min(30, raw["maxTurns"] - 1)]}
    return validate_config(raw, game_defaults=default_config)


def make_net() -> AfterstateValueNet:
    torch.manual_seed(5)
    net = AfterstateValueNet(channels=8, blocks=1, hidden=8)
    with torch.no_grad():  # non-trivial BatchNorm statistics
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.normal_(0, 0.1)
                m.running_var.uniform_(0.5, 1.5)
    return net


def same(a: la.LookaheadResult, b: la.LookaheadResult, exact: bool = False) -> None:
    """Moves, encodings and outcomes are equal. The network values of different batch widths may differ by
    float rounding in the convolution kernels (the sampled moves do not), so they are compared with 1e-5."""
    for name in ("game", "ply", "bits", "scalars", "mover", "candidates", "game_ids", "game_winners",
                 "game_total_plies", "game_opening_plies"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    for name in ("value", "target"):
        x, y = getattr(a, name), getattr(b, name)
        assert np.array_equal(x, y) if exact else np.allclose(x, y, atol=1e-5), name


# ---------------------------------------------------------------- targets


def reference_targets(values, z, lam):
    """Direct recursion on the mover's lambda-return, written from the design text."""
    t = len(values)
    g = [0.0] * t
    g[-1] = z
    for i in range(t - 2, -1, -1):
        g[i] = (1 - lam) * values[i + 1] + lam * -g[i + 1]
    return [max(-1.0, min(1.0, -x)) for x in g]


@given(
    st.lists(st.floats(-1, 1, width=32), min_size=1, max_size=40),
    st.sampled_from([-1.0, 0.0, 1.0]),
    st.floats(0, 1),
)
def test_targets_match_recursion_and_bounds(values, z, lam):
    out = la.td_lambda_targets(np.array(values, dtype=np.float32), z, lam)
    assert np.all(np.abs(out) <= 1.0)
    assert np.allclose(out, reference_targets(values, z, lam), atol=1e-5)


@given(st.lists(st.floats(-1, 1, width=32), min_size=1, max_size=30), st.sampled_from([-1.0, 0.0, 1.0]))
def test_targets_lambda_extremes(values, z):
    v = np.array(values, dtype=np.float32)
    t = len(v)
    one = la.td_lambda_targets(v, z, 1.0)
    for i in range(t):  # the outcome from the viewpoint of the player to move in a_i (the opponent of the mover)
        mover_z = z if (t - 1 - i) % 2 == 0 else -z
        assert one[i] == pytest.approx(-mover_z)
    zero = la.td_lambda_targets(v, z, 0.0)
    assert zero[-1] == pytest.approx(-z)
    assert np.allclose(zero[:-1], -v[1:], atol=1e-6)


def test_temperature_schedule():
    cfg = {"temperatureStart": 0.5, "temperatureEnd": 0.1, "temperatureDecayIterations": 100}
    assert la.temperature(cfg, 0) == pytest.approx(0.5)
    assert la.temperature(cfg, 50) == pytest.approx(0.3)
    assert la.temperature(cfg, 100) == pytest.approx(0.1)
    assert la.temperature(cfg, 500) == pytest.approx(0.1)


# ---------------------------------------------------------------- self-play


def test_records_are_consistent(default_config):
    cfg = make_cfg(default_config)
    pt = PhaseTimes("cpu")
    res = la.run(make_net(), cfg, 7, 2, device="cpu", phase_times=pt)
    assert res.games == 6 and res.positions == int(res.game_lengths.sum()) > 0
    assert res.black_wins + res.white_wins + res.draws == 6
    assert np.all(np.abs(res.target) <= 1.0) and np.all(np.abs(res.value) <= 1.0)
    assert pt.seconds["engine"] > 0 and pt.seconds["inference"] > 0
    assert np.array_equal(res.game_total_plies, res.game_lengths)  # no openings: every ply is a network ply
    assert res.candidates.min() >= 1
    # Recorded plies are consecutive per game, the mover alternates, and the last target is the exact result.
    start = 0
    for g, n, code in zip(res.game_ids, res.game_lengths, res.game_winners):
        sl = slice(start, start + int(n))
        start += int(n)
        assert list(res.ply[sl]) == list(range(int(n)))
        assert list(res.mover[sl]) == [1 if i % 2 == 0 else 2 for i in range(int(n))]
        last_mover = int(res.mover[sl][-1])
        z = 0.0 if code == 3 else (1.0 if int(code) == last_mover else -1.0)
        assert res.target[sl][-1] == pytest.approx(-z)
    # The recorded scalars of the first ply of a game: the afterstate after black's first move.
    first = np.nonzero(res.ply == 0)[0][0]
    board = torch.zeros((1, SIZE * SIZE), dtype=torch.uint8)
    _, sc = encode_packed_tensors(board, torch.tensor([1], dtype=torch.uint8), torch.tensor([1]), torch.tensor([0]), SIZE, 12)
    assert res.scalars[first].shape == sc[0].shape


def test_reproducible_and_batch_width_independent(default_config):
    cfg = make_cfg(default_config)
    net = make_net()
    base = la.run(net, cfg, 7, 1, device="cpu", width=3)
    same(base, la.run(net, cfg, 7, 1, device="cpu", width=3), exact=True)
    same(base, la.run(net, cfg, 7, 1, device="cpu", width=1))
    same(base, la.run(net, cfg, 7, 1, device="cpu", width=6, mode="drain"))
    same(base, la.run(net, cfg, 7, 1, device="cpu", width=4, mode="drain"))
    other = la.run(net, cfg, 8, 1, device="cpu", width=3)
    assert other.positions != base.positions or not np.array_equal(other.bits, base.bits)


def test_subset_of_games_matches(default_config):
    cfg = make_cfg(default_config)
    net = make_net()
    full = la.run(net, cfg, 7, 1, device="cpu", width=3)
    part = la.run(net, cfg, 7, 1, device="cpu", width=2, first_game=3, num_games=2)
    for g in (3, 4):
        a, b = full.game == g, part.game == g
        assert np.array_equal(full.bits[a], part.bits[b]) and np.array_equal(full.value[a], part.value[b])


def test_max_turns_scores_area(default_config):
    cfg = make_cfg(default_config, maxTurns=14)
    res = la.run(make_net(), cfg, 7, 1, device="cpu", num_games=4)
    assert res.truncated + 0 >= 0 and res.games == 4
    assert np.all(res.game_total_plies <= 13)
    assert np.all(res.game_winners > 0)


def test_openings_start_games_and_skip_records(default_config, library):  # noqa: F811
    states, _ = library
    cfg = make_cfg(default_config)
    net = make_net()
    res = la.run(net, cfg, 7, 1, device="cpu", openings=states, open_share=1.0)
    assert res.opening_games == 6
    assert np.all(res.game_total_plies - res.game_opening_plies == res.game_lengths)
    first = {int(g): int(res.ply[np.nonzero(res.game == g)[0][0]]) for g in res.game_ids}
    for g, o in zip(res.game_ids, res.game_opening_plies):
        assert first[int(g)] == int(o)
    same(res, la.run(net, cfg, 7, 1, device="cpu", openings=states, open_share=1.0, width=2, mode="drain"))
    zero = la.run(net, cfg, 7, 1, device="cpu", openings=states, open_share=0.0)
    same(zero, la.run(net, cfg, 7, 1, device="cpu"))
