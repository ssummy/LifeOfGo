"""Lookahead configuration: error messages, resume checks and trainer dispatch (task 26.22).

Field-by-field rejection and the default values are already covered in ``test_config.py``; this file covers the
parts around them: the message text, the resume rules and that ``trainer: "policy"`` still runs the old Trainer.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import train
from config import ConfigError, validate_config
from train import EXIT_OK, TrainError, check_resume_config


def test_error_names_the_field_and_the_cross_field_rule() -> None:
    with pytest.raises(ConfigError, match=r"lookahead\.temperatureEnd.*lookahead\.temperatureStart"):
        validate_config({"lookahead": {"temperatureStart": 0.2, "temperatureEnd": 0.3}})
    with pytest.raises(ConfigError, match=r"lookahead\.warmStart"):
        validate_config({"lookahead": {"warmStart": 3}})
    with pytest.raises(ConfigError, match=r"lookahead\.nope"):
        validate_config({"lookahead": {"nope": 1}})
    with pytest.raises(ConfigError, match="trainer"):
        validate_config({"trainer": "td"})


def test_partial_lookahead_override_keeps_other_defaults() -> None:
    base = validate_config({})["lookahead"]
    over = validate_config({"lookahead": {"lambda": 0.5, "channels": 8}})["lookahead"]
    assert over["lambda"] == 0.5 and over["channels"] == 8
    assert {k: v for k, v in over.items() if k not in ("lambda", "channels")} == {
        k: v for k, v in base.items() if k not in ("lambda", "channels")
    }


@pytest.mark.parametrize(
    "change",
    [
        {"searchRadius": 3},
        {"maxCandidates": 8},
        {"lambda": 0.5},
        {"channels": 8},
        {"blocks": 1},
        {"valueHidden": 16},
        {"warmStart": {"method": "evo-outcomes"}},
        {"temperatureStart": 0.4},
        {"gamesPerIteration": 3},
    ],
)
def test_resume_refuses_a_changed_data_or_network_field(change: dict) -> None:
    cur = validate_config({})
    key = next(iter(change))
    name = f"lookahead.{key}" + (".method" if key == "warmStart" else "")
    with pytest.raises(TrainError, match=name.replace(".", r"\.")):
        check_resume_config(cur, validate_config({"lookahead": change}))


def test_resume_accepts_a_changed_play_candidate_count_and_run_length() -> None:
    """``playMaxCandidates`` only enters the manifest; ``iterations`` and the budget may grow on resume."""
    cur = validate_config({})
    check_resume_config(cur, validate_config({"lookahead": {"playMaxCandidates": 8}}))
    check_resume_config(cur, validate_config({"iterations": 5, "trainingBudgetSeconds": 60}))


def _write(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_trainer_field_selects_the_trainer_class(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``policy`` runs the old Trainer and ``lookahead`` the LookaheadTrainer; neither is started for real."""
    seen: list[str] = []

    def fake_run(self) -> int:
        seen.append(type(self).__name__)
        return EXIT_OK

    monkeypatch.setattr(train.Trainer, "run", fake_run)
    args = ["--run-dir", str(tmp_path / "run"), "--checkpoint-dir", str(tmp_path / "ck")]
    assert train.main(["--config", str(_write(tmp_path, {"trainer": "policy"})), *args]) == EXIT_OK
    assert train.main(["--config", str(_write(tmp_path, {"trainer": "lookahead"})), *args]) == EXIT_OK
    assert seen == ["Trainer", "LookaheadTrainer"]


def test_invalid_trainer_exits_with_the_config_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = train.main(["--config", str(_write(tmp_path, {"trainer": "x"})), "--run-dir", str(tmp_path)])
    assert code == train.EXIT_CONFIG
    assert "trainer" in capsys.readouterr().err
