"""Opening_Loader and opening conformance tests (Requirements 22.10 to 22.14)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

import conformance
import openings
from config import ConfigError
from conftest import cuda_available, load_golden
from openings import OpeningLibraryError, canonical_body_sha256, load_library, load_library_or_exit
from pyengine.board import position_key_hash, get_zobrist

DEVICES = ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda, pytest.mark.skipif(not cuda_available(), reason="no CUDA")])]
META = {"engineVersion": "v1"}
CFG = {"plyRange": [1, 50]}


def _library(positions, engine="v1", size=9, fmt="glopen-v1"):
    black = sum(p["toMove"] == "black" for p in positions)
    return {
        "header": {
            "format": fmt,
            "engineVersion": engine,
            "boardSize": size,
            "perSide": 1,
            "gameConfig": {"komi": 6.5, "lifeActivationTurn": 15},
            "counts": {"black": black, "white": len(positions) - black, "total": len(positions)},
            "bodySha256": canonical_body_sha256(positions),
        },
        "positions": positions,
    }


def _pos(moves, to_move):
    return {"toMove": to_move, "ply": len(moves), "agents": "proliferator-proliferator", "gameSeed": 1, "moves": moves}


GOOD = [_pos([40, 32, 42], "white"), _pos([40, 32, 42, 48], "black"), _pos([40, -1], "black")]


def _write(tmp_path: Path, lib) -> Path:
    path = tmp_path / "lib.json"
    path.write_text(json.dumps(lib), encoding="utf-8")
    return path


@pytest.mark.parametrize("device", DEVICES)
def test_load_replays_state_and_history(tmp_path, device):
    states = load_library(_write(tmp_path, _library(GOOD)), META, CFG, device)
    assert states.count == 3
    assert states.turn.tolist() == [4, 5, 3]
    assert states.ply.tolist() == [3, 4, 2]
    assert states.n_hist.tolist() == [4, 5, 3]
    assert states.passes.tolist() == [0, 0, 1]
    assert states.hash_table.shape == (3, 5, 2)
    zob = get_zobrist(9, "cpu")
    assert torch.equal(states.hash_table[0, 0], position_key_hash("b:" + "0" * 81, zob))
    assert bool((states.hash_table[0, 1:4] != 0).any(dim=1).all())
    assert bool((states.hash_table[0, 4] == 0).all())  # unused rows stay zero


def test_ply_range_filters_in_file_order(tmp_path):
    states = load_library(_write(tmp_path, _library(GOOD)), META, {"plyRange": [3, 4]})
    assert states.source_index.tolist() == [0, 1]
    with pytest.raises(ConfigError, match="openings.plyRange"):
        load_library(_write(tmp_path, _library(GOOD)), META, {"plyRange": [10, 20]})


def test_chunks_give_same_result(tmp_path):
    whole = load_library(_write(tmp_path, _library(GOOD)), META, CFG)
    batches = openings.replay_positions([p["moves"] for p in GOOD], size=9, komi=6.5, life_activation_turn=15, chunk=2)
    assert [b.batch for b in batches] == [2, 1]
    assert torch.equal(torch.cat([b.board for b in batches]), whole.board)


def _defect_cases():
    base = _library(GOOD)

    def mut(fn):
        lib = copy.deepcopy(base)
        fn(lib)
        return lib

    return {
        "format": (mut(lambda l: l["header"].update(format="glopen-v0")), "format version"),
        "sha": (mut(lambda l: l["header"].update(bodySha256="0" * 64)), "bodySha256"),
        "move": (mut(lambda l: l["positions"][0]["moves"].__setitem__(0, 41)), "bodySha256"),
        "ply": (mut(lambda l: l["positions"][0].update(ply=9)), "ply"),
        "counts": (mut(lambda l: l["header"]["counts"].update(black=5)), "counts"),
        "engine": (mut(lambda l: l["header"].update(engineVersion="old")), "npm run openings -w tools/training"),
    }


@pytest.mark.parametrize("name", list(_defect_cases()))
def test_defects_name_file_and_problem(tmp_path, name):
    lib, needle = _defect_cases()[name]
    path = _write(tmp_path, lib)
    with pytest.raises(OpeningLibraryError) as err:
        load_library(path, META, CFG)
    assert str(path) in str(err.value) and needle in str(err.value)


def test_unreadable_files_exit_nonzero(tmp_path, capsys):
    truncated = tmp_path / "truncated.json"
    truncated.write_text(json.dumps(_library(GOOD))[:60], encoding="utf-8")
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{not json", encoding="utf-8")
    for path in (tmp_path / "missing.json", truncated, invalid):
        with pytest.raises(SystemExit) as exit_info:
            load_library_or_exit(path, META, CFG)
        assert exit_info.value.code == 1
        assert str(path) in capsys.readouterr().err


def test_rejected_action_names_position_and_ply(tmp_path):
    bad = [_pos([40, 32], "black"), _pos([40, 40], "black")]  # second point is occupied
    path = _write(tmp_path, _library(bad))
    with pytest.raises(OpeningLibraryError) as err:
        load_library(path, META, CFG)
    msg = str(err.value)
    assert str(path) in msg and "position 1" in msg and "ply 1" in msg and "occupied" in msg.lower()


def test_wrong_side_recorded_is_caught(tmp_path):
    path = _write(tmp_path, _library([_pos([40, 32], "white")]))
    with pytest.raises(OpeningLibraryError, match="position 0"):
        load_library(path, META, CFG)


@pytest.mark.parametrize("device", DEVICES)
def test_golden_openings_gate(device):
    golden = {n: load_golden(n) for n in ("meta", "openings")}
    assert conformance._check_openings(golden["openings"], golden["meta"], torch.device(device)) == len(golden["openings"]["vectors"])


def test_gate_report_and_mutation_zeroed_history(monkeypatch):
    report = conformance.check_golden("cpu", games=2)
    assert report["openingVectors"] > 0
    real = openings.replay_positions

    def zeroed(*a, **k):
        batches = real(*a, **k)
        for b in batches:
            b.hash_table.zero_()
        return batches

    monkeypatch.setattr(conformance, "replay_positions", zeroed)
    with pytest.raises(conformance.ConformanceFailure, match="opening-vectors"):
        conformance.check_golden("cpu", games=2)


def test_gate_detects_changed_vector(tmp_path):
    golden = load_golden("openings")
    golden["vectors"][3]["board"] = "1" + golden["vectors"][3]["board"][1:]
    with pytest.raises(conformance.ConformanceFailure, match="board differs"):
        conformance._check_openings(golden, load_golden("meta"), torch.device("cpu"))
