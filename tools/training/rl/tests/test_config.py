"""Config validation tests (Requirements 6.5, 6.9, 6.12)."""
from __future__ import annotations

import json

import pytest

from config import ConfigError, load_config, load_config_or_exit, validate_config


def test_default_config_loads_and_uses_golden_game_config(golden):
    cfg = load_config()
    assert cfg["game"] == golden("meta")["defaultConfig"]
    assert cfg["selfPlay"]["backend"] == "python-batched"
    assert cfg["training"]["batchSize"] == 256


def test_lookahead_defaults_and_policy_still_selectable():
    cfg = validate_config({})
    assert cfg["trainer"] == "lookahead"
    assert cfg["lookahead"] == {
        "searchRadius": 2, "maxCandidates": 16, "playMaxCandidates": 32,
        "temperatureStart": 0.5, "temperatureEnd": 0.1, "temperatureDecayIterations": 100,
        "lambda": 0.8, "gamesPerIteration": 128, "valueHidden": 32, "blocks": 2, "channels": 16,
        "warmStart": {"method": "off", "steps": 0, "games": 200},
    }
    pol = validate_config({"trainer": "policy"})
    assert pol["trainer"] == "policy" and pol["network"] == {"channels": 32, "blocks": 4}


def test_warm_start_partial_override_keeps_other_fields():
    ws = validate_config({"lookahead": {"warmStart": {"method": "evo-eval", "steps": 50}}})["lookahead"]["warmStart"]
    assert ws == {"method": "evo-eval", "steps": 50, "games": 200}


def test_resume_compares_trainer_and_data_changing_lookahead_fields():
    from train import TrainError, check_resume_config

    cur = validate_config({})
    check_resume_config(cur, cur)
    check_resume_config(cur, validate_config({"lookahead": {"playMaxCandidates": 8}}))
    with pytest.raises(TrainError, match="lookahead.maxCandidates"):
        check_resume_config(cur, validate_config({"lookahead": {"maxCandidates": 8}}))
    with pytest.raises(TrainError, match="lookahead.warmStart.method"):
        check_resume_config(cur, validate_config({"lookahead": {"warmStart": {"method": "evo-eval"}}}))
    # a checkpoint without `trainer` counts as "policy"
    old = {k: v for k, v in validate_config({"trainer": "policy"}).items() if k not in ("trainer", "lookahead")}
    with pytest.raises(TrainError, match="trainer"):
        check_resume_config(old, cur)
    # the policy trainer ignores the lookahead section and accepts an old checkpoint
    check_resume_config(old, validate_config({"trainer": "policy", "lookahead": {"lambda": 0.5}}))
    with pytest.raises(TrainError, match="trainer"):
        check_resume_config(cur, validate_config({"trainer": "policy"}))


def test_partial_override_merges():
    cfg = validate_config({"network": {"blocks": 1, "channels": 8}, "seed": 7})
    assert cfg["network"] == {"channels": 8, "blocks": 1}
    assert cfg["seed"] == 7
    assert cfg["training"]["replayWindow"] == 20000


def test_game_override_keeps_other_golden_fields(golden):
    cfg = validate_config({"game": {"size": 9}})
    assert cfg["game"]["size"] == 9
    assert cfg["game"]["lifeActivationTurn"] == golden("meta")["defaultConfig"]["lifeActivationTurn"]


@pytest.mark.parametrize(
    "raw, field",
    [
        ({"seed": -1}, "seed"),
        ({"seed": True}, "seed"),
        ({"iterations": 0}, "iterations"),
        ({"trainingBudgetSeconds": 0}, "trainingBudgetSeconds"),
        ({"maxTurns": 1}, "maxTurns"),
        ({"passMinTurn": 400}, "passMinTurn"),
        ({"game": {"size": 15}}, "game.size"),
        ({"game": {"lifeActivationTurn": 0}}, "game.lifeActivationTurn"),
        ({"game": {"repetitionRule": "ko"}}, "game.repetitionRule"),
        ({"game": {"bogus": 1}}, "game.bogus"),
        ({"selfPlay": {"backend": "gpu"}}, "selfPlay.backend"),
        ({"selfPlay": {"gameBatchWidth": 0}}, "selfPlay.gameBatchWidth"),
        ({"selfPlay": {"tempEarly": 0}}, "selfPlay.tempEarly"),
        ({"selfPlay": {"gamesPerIteration": 1.5}}, "selfPlay.gamesPerIteration"),
        ({"network": {"channels": 33}}, "network.channels"),
        ({"network": {"blocks": 5}}, "network.blocks"),
        ({"training": {"learningRate": float("nan")}}, "training.learningRate"),
        ({"training": {"amp": "yes"}}, "training.amp"),
        ({"training": {"batchSize": 512, "replayWindow": 100}}, "training.replayWindow"),
        ({"training": {"normalizeAdvantages": 1}}, "training.normalizeAdvantages"),
        ({"training": {"logpFloor": 0.5}}, "training.logpFloor"),
        ({"training": {"logpFloor": "low"}}, "training.logpFloor"),
        ({"training": {"logpFloor": float("nan")}}, "training.logpFloor"),
        ({"training": {"entropyWarn": -0.1}}, "training.entropyWarn"),
        ({"training": {"entropyWarn": "x"}}, "training.entropyWarn"),
        ({"runtime": {"device": "tpu"}}, "runtime.device"),
        ({"runtime": {"gpuMemoryLimitGB": -1}}, "runtime.gpuMemoryLimitGB"),
        ({"unknownField": 1}, "unknownField"),
        ({"network": 3}, "network"),
        ({"trainer": "mcts"}, "trainer"),
        ({"lookahead": {"searchRadius": 0}}, "lookahead.searchRadius"),
        ({"lookahead": {"maxCandidates": 129}}, "lookahead.maxCandidates"),
        ({"lookahead": {"playMaxCandidates": 0}}, "lookahead.playMaxCandidates"),
        ({"lookahead": {"temperatureStart": 0}}, "lookahead.temperatureStart"),
        ({"lookahead": {"temperatureEnd": 0.9}}, "lookahead.temperatureEnd"),
        ({"lookahead": {"temperatureDecayIterations": 0}}, "lookahead.temperatureDecayIterations"),
        ({"lookahead": {"lambda": 1.5}}, "lookahead.lambda"),
        ({"lookahead": {"gamesPerIteration": 0}}, "lookahead.gamesPerIteration"),
        ({"lookahead": {"valueHidden": 65}}, "lookahead.valueHidden"),
        ({"lookahead": {"blocks": 5}}, "lookahead.blocks"),
        ({"lookahead": {"channels": 0}}, "lookahead.channels"),
        ({"lookahead": {"bogus": 1}}, "lookahead.bogus"),
        ({"lookahead": {"warmStart": {"method": "x"}}}, "lookahead.warmStart.method"),
        ({"lookahead": {"warmStart": {"steps": -1}}}, "lookahead.warmStart.steps"),
        ({"lookahead": {"warmStart": {"games": 0}}}, "lookahead.warmStart.games"),
        ({"lookahead": {"warmStart": {"bogus": 1}}}, "lookahead.warmStart.bogus"),
    ],
)
def test_invalid_field_is_named(raw, field):
    with pytest.raises(ConfigError) as info:
        validate_config(raw)
    assert info.value.field == field
    assert field in str(info.value)


def test_bounded_loss_defaults_and_neg_inf_floor():
    import math

    tr = load_config()["training"]
    assert tr["normalizeAdvantages"] is True
    assert tr["logpFloor"] == pytest.approx(math.log(0.001))
    assert tr["entropyWarn"] == 0.5
    assert (tr["replayRatio"], tr["learningRate"]) == (1, 0.0003)
    assert validate_config({"training": {"logpFloor": float("-inf")}})["training"]["logpFloor"] == float("-inf")


def test_openings_defaults():
    from config import open_share_at

    cfg = load_config()
    assert cfg["openings"]["plyRange"] == [20, 120]
    assert cfg["openings"]["shortGamePlies"] == 30
    assert open_share_at(cfg, 0) == 0.9
    assert open_share_at(cfg, 100) == pytest.approx(0.5)
    assert open_share_at(cfg, 200) == 0.5
    assert open_share_at(cfg, 1000) == 0.5


def test_open_share_step_and_disabled():
    from config import open_share_at

    cfg = validate_config({"openings": {"schedule": "step", "stepIteration": 5}})
    assert open_share_at(cfg, 4) == 0.9
    assert open_share_at(cfg, 5) == 0.5
    off = validate_config({"openings": {"enabled": False}})
    assert open_share_at(off, 0) == 0.0


@pytest.mark.parametrize(
    "op, field",
    [
        ({"openingShare": 1.5}, "openings.openingShare"),
        ({"openingShareFloor": -0.1}, "openings.openingShareFloor"),
        ({"openingShareFloor": 0.95}, "openings.openingShareFloor"),
        ({"schedule": "cosine"}, "openings.schedule"),
        ({"decayIterations": 0}, "openings.decayIterations"),
        ({"stepIteration": -1}, "openings.stepIteration"),
        ({"plyRange": [50, 40]}, "openings.plyRange"),
        ({"plyRange": [20, 300]}, "openings.plyRange"),
        ({"shortGamePlies": 0}, "openings.shortGamePlies"),
        ({"libraryPath": ""}, "openings.libraryPath"),
        ({"bogus": 1}, "openings.bogus"),
    ],
)
def test_invalid_openings_field_is_named(op, field):
    with pytest.raises(ConfigError) as info:
        validate_config({"openings": op})
    assert info.value.field == field


def test_exit_non_zero_naming_field(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"network": {"channels": 99}}), encoding="utf-8")
    with pytest.raises(SystemExit) as info:
        load_config_or_exit(path)
    assert info.value.code != 0
    assert "network.channels" in capsys.readouterr().err


def test_unreadable_and_malformed_files(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad)
