"""Warm start (Requirement 28, task 26.13): targets, artifact check and the Node game generator."""
from __future__ import annotations

import numpy as np
import pytest

import warmstart
from warmstart import FLAG_LAST_PLY, FLAG_TERMINAL, WarmStartError, build_targets, check_evo_artifact


def _records(scores, rewards, flags) -> np.ndarray:
    bpp = 11  # bytes per bit plane of a 9x9 board
    dt = np.dtype([("bits", "u1", (4 * bpp,)), ("scalars", "<f4", (4,)), ("action", "<i2"), ("reward", "i1"),
                   ("temperature", "<f4"), ("flags", "u1")])  # fmt: skip
    rec = np.zeros(len(scores), dtype=dt)
    rec["temperature"], rec["reward"], rec["flags"] = scores, rewards, flags
    return rec


def _target_dtype() -> np.dtype:
    return np.dtype([("bits", "u1", (44,)), ("scalars", "<f4", (4,)), ("target", "<f4")])


def test_targets_follow_the_orientation_and_terminal_rule() -> None:
    # one game of three plies: black, white, black moves and black wins by the terminal third ply
    rec = _records([2.0, -1.0, 0.0], [1, -1, 1], [0, 0, FLAG_TERMINAL | FLAG_LAST_PLY])
    out, info = build_targets(rec, "evo-eval", 0.8, _target_dtype())
    s = info["scale"]
    assert out["target"][0] == pytest.approx(-np.tanh(2.0 / s), abs=1e-6)
    assert out["target"][2] == -1.0  # terminal: the player to move in the afterstate lost
    mc, _ = build_targets(rec, "evo-outcomes", 1.0, _target_dtype())  # lambda 1: the Monte Carlo outcome
    assert list(mc["target"]) == [-1.0, 1.0, -1.0]
    assert np.all(np.abs(build_targets(rec, "evo-outcomes", 0.8, _target_dtype())[0]["target"]) <= 1.0)


def test_missing_or_corrupt_artifact_names_the_file(tmp_path) -> None:
    with pytest.raises(WarmStartError, match="manifest.json"):
        check_evo_artifact(tmp_path)
    shipped = check_evo_artifact(warmstart.DEFAULT_EVO_DIR)
    assert shipped["kind"] == "heuristic-weights"


def test_node_games_are_reproducible_and_well_formed() -> None:
    cfg = {"seed": 5, "maxTurns": 40, "game": {"size": 9}}
    a = warmstart.generate_games(cfg, warmstart.DEFAULT_EVO_DIR, 2)
    b = warmstart.generate_games(cfg, warmstart.DEFAULT_EVO_DIR, 2)
    assert a.tobytes() == b.tobytes() and len(a) > 0
    assert int(((a["flags"] & FLAG_LAST_PLY) != 0).sum()) == 2
