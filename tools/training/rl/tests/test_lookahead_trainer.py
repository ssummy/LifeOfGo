"""Lookahead trainer smoke test (task 26.22): tiny CPU runs end to end through ``train.main``.

One iteration plays 2 games on a 9x9 board with a 1 block x 8 channel network. The runs cover the log line,
the exported artifact (loaded and played by the TypeScript loader), the warm start (run once, skipped on
resume) and the equality of a straight run and a stop-and-resume run.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

import train

TRAINING_DIR = Path(__file__).resolve().parents[2]

TINY = {
    "seed": 3,
    "trainer": "lookahead",
    "game": {"size": 9},
    "maxTurns": 24,
    "passMinTurn": 12,
    "trainingBudgetSeconds": 600,
    "selfPlay": {"gameBatchWidth": 4},
    "training": {"batchSize": 8, "replayWindow": 64},
    "lookahead": {
        "gamesPerIteration": 2, "channels": 8, "blocks": 1, "valueHidden": 8,
        "maxCandidates": 4, "playMaxCandidates": 4,
        "warmStart": {"method": "evo-outcomes", "steps": 3, "games": 2},
    },
    "openings": {"enabled": False, "plyRange": [2, 10], "shortGamePlies": 4},
    "runtime": {"device": "cpu"},
}

ITERATION_FIELDS = {
    "event", "trainer", "iteration", "games", "positions", "shortGameFraction", "whiteWinShare", "blackWinShare",
    "valueLoss", "meanChosenValue", "positionsPerSecond", "temperature", "trainSteps", "candidateCount",
}


def _run(tmp: Path, name: str, iterations: int, *extra: str, cfg: dict | None = None) -> int:
    raw = {**TINY, **(cfg or {}), "iterations": iterations}
    path = tmp / f"{name}.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return train.main([
        "--config", str(path), "--run-dir", str(tmp / name / "run"), "--checkpoint-dir", str(tmp / name / "ck"),
        "--out", str(tmp / name / "art"), *extra,
    ])  # fmt: skip


def _events(tmp: Path, name: str) -> list[dict]:
    lines = (tmp / name / "run" / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _weights_sha(tmp: Path, name: str) -> str:
    return hashlib.sha256((tmp / name / "art" / "weights.bin").read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("lookahead-smoke")
    # The conformance gate replays the golden games (about 30 s on the CPU); test_reference.py covers it.
    patch = pytest.MonkeyPatch()
    patch.setattr(train, "run_golden_check", lambda device: {"seconds": 0.0})
    try:
        assert _run(tmp, "straight", 2) == train.EXIT_OK
        assert _run(tmp, "split", 2, "--stop-after-iterations", "1") == train.EXIT_OK
        assert _run(tmp, "split", 2, "--resume") == train.EXIT_OK
    finally:
        patch.undo()
    return tmp


def test_iteration_log_line_has_the_documented_fields(runs: Path) -> None:
    its = [e for e in _events(runs, "straight") if e["event"] == "iteration"]
    assert [e["iteration"] for e in its] == [0, 1]
    first = its[0]
    assert ITERATION_FIELDS <= set(first)
    assert first["trainer"] == "lookahead" and first["games"] == 2 and first["positions"] > 0
    assert first["trainSteps"] > 0 and first["valueLoss"] >= 0 and -1 <= first["meanChosenValue"] <= 1
    assert 0 <= first["whiteWinShare"] <= 1 and 0 <= first["shortGameFraction"] <= 1
    assert first["temperature"] > its[1]["temperature"] >= 0.1 - 1e-9 or first["temperature"] == its[1]["temperature"]


def test_exported_artifact_is_an_afterstate_value_manifest(runs: Path) -> None:
    manifest = json.loads((runs / "straight" / "art" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["kind"] == "afterstate-value" and manifest["experimental"] is True
    assert manifest["search"] == {"radius": 2, "maxCandidates": 4}
    assert manifest["policy"] == {"passMinTurn": 12} and manifest["supportedSizes"] == [9]
    assert manifest["progress"]["count"] == 2


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_exported_artifact_loads_and_plays_legal_moves_in_typescript(runs: Path) -> None:
    helper = Path(__file__).with_name("ts_lookahead_play.ts")
    proc = subprocess.run(
        ["node", "--import", "tsx", str(helper), str(runs / "straight" / "art"), "9"],
        cwd=TRAINING_DIR, capture_output=True, text=True, timeout=180,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["ok"], result
    assert result["kind"] == "afterstate-value" and result["legal"] and result["moves"] > 0


def test_resumed_run_equals_the_straight_run(runs: Path) -> None:
    assert _weights_sha(runs, "split") == _weights_sha(runs, "straight")
    straight = [e for e in _events(runs, "straight") if e["event"] == "iteration"]
    split = [e for e in _events(runs, "split") if e["event"] == "iteration"]
    keys = ("iteration", "games", "positions", "valueLoss", "meanChosenValue", "blackWinShare", "whiteWinShare")
    assert [{k: e[k] for k in keys} for e in split] == [{k: e[k] for k in keys} for e in straight]
    def stable(name: str) -> dict:
        m = json.loads((runs / name / "art" / "manifest.json").read_text(encoding="utf-8"))
        m["progress"].pop("trainingSeconds")  # wall time
        m.pop("trainedAt", None)
        return m

    assert stable("split") == stable("straight")


def test_warm_start_runs_once_and_is_skipped_on_resume(runs: Path) -> None:
    stages = [(e.get("stage"), e["method"]) for e in _events(runs, "split") if e["event"] == "warmStart"]
    assert stages == [("start", "evo-outcomes"), ("end", "evo-outcomes"), ("skipped", "evo-outcomes")]
    end = next(e for e in _events(runs, "split") if e["event"] == "warmStart" and e["stage"] == "end")
    assert end["steps"] == 3 and end["loss"] is not None
    skipped = next(e for e in _events(runs, "split") if e.get("stage") == "skipped")
    assert skipped["done"] is True and skipped["steps"] == 3


def test_resume_with_a_changed_trainer_is_refused(
    runs: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train, "run_golden_check", lambda device: {"seconds": 0.0})
    code = _run(runs, "split", 3, "--resume", cfg={"trainer": "policy"})
    assert code == train.EXIT_CHECKPOINT
    assert "trainer" in capsys.readouterr().err
