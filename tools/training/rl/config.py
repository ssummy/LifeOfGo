"""RL trainer configuration: load and validate (Requirements 6.5, 6.9, 6.12, 6.21).

``load_config(path)`` reads a JSON file, merges it over the defaults in ``config.default.json``,
and validates every field. The game configuration (board size, komi, ``lifeActivationTurn`` and so on)
is never hard-coded here: its defaults come from the ``defaultConfig`` field of the golden
``meta.json``, which is a copy of the TypeScript Engine ``DEFAULT_CONFIG``.

An invalid field raises ``ConfigError`` with the dotted field name (``selfPlay.gameBatchWidth``).
``load_config_or_exit`` prints the message and exits with status 2, which is what ``train.py`` uses.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = HERE / "config.default.json"
GOLDEN_META_PATH = HERE.parent / "fixtures" / "golden" / "meta.json"

BACKENDS = ("python-batched", "node-reference")
DEVICES = ("auto", "cpu", "cuda")
BOARD_SIZES = (9, 13, 19)
REPETITION_RULES = ("positional-superko", "border")
OPENING_SCHEDULES = ("linear", "step")
MAX_CHANNELS = 32
MAX_BLOCKS = 4
MAX_VALUE_HIDDEN = 64
TRAINERS = ("lookahead", "policy")
WARM_START_METHODS = ("off", "evo-eval", "evo-outcomes")
RADIUS_RANGE = (1, 4)  # AFTERSTATE_RADIUS_RANGE of the artifact manifest
MAX_CANDIDATES_RANGE = (1, 128)  # AFTERSTATE_MAX_CANDIDATES_RANGE of the artifact manifest
EXIT_INVALID_CONFIG = 2


class ConfigError(ValueError):
    """An invalid configuration field. ``field`` is the dotted path of the offending field."""

    def __init__(self, field: str, message: str) -> None:
        self.field = field
        self.message = message
        super().__init__(f"invalid config field '{field}': {message}")


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    import math

    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _int(path: str, v: Any, lo: int, hi: int | None = None) -> int:
    if not _is_int(v) or v < lo or (hi is not None and v > hi):
        rng = f"an integer >= {lo}" if hi is None else f"an integer from {lo} to {hi}"
        raise ConfigError(path, f"must be {rng}, got {v!r}")
    return v


def _num(path: str, v: Any, lo: float, hi: float | None = None, *, lo_open: bool = False) -> float:
    ok = _is_num(v) and (v > lo if lo_open else v >= lo) and (hi is None or v <= hi)
    if not ok:
        rel = ">" if lo_open else ">="
        rng = f"a number {rel} {lo}" if hi is None else f"a number {rel} {lo} and <= {hi}"
        raise ConfigError(path, f"must be {rng}, got {v!r}")
    return float(v)


def _bool(path: str, v: Any) -> bool:
    if not isinstance(v, bool):
        raise ConfigError(path, f"must be true or false, got {v!r}")
    return v


def _logp_floor(path: str, v: Any) -> float:
    """A number at most 0; negative infinity is allowed here (it disables the floor)."""
    import math

    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(v) and v <= 0
    if not ok:
        raise ConfigError(path, f"must be a number <= 0 (-Infinity disables the floor), got {v!r}")
    return float(v)


def _choice(path: str, v: Any, options: tuple) -> Any:
    if v not in options or isinstance(v, bool):
        raise ConfigError(path, f"must be one of {list(options)}, got {v!r}")
    return v


def _section(path: str, v: Any, allowed: set[str]) -> dict:
    if not isinstance(v, dict):
        raise ConfigError(path, "must be an object")
    for key in v:
        if key not in allowed:
            raise ConfigError(f"{path}.{key}", "unknown field")
    return v


def load_golden_default_game_config(meta_path: Path | None = None) -> dict[str, Any]:
    """The Engine default game configuration, as recorded in the golden ``meta.json``."""
    path = meta_path or GOLDEN_META_PATH
    try:
        with path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        game = meta["defaultConfig"]
    except (OSError, ValueError, KeyError) as exc:
        raise ConfigError(
            "game",
            f"cannot read defaultConfig from {path} ({exc}); run `npm run golden`",
        ) from exc
    if not isinstance(game, dict):
        raise ConfigError("game", f"defaultConfig in {path} is not an object")
    return dict(game)


def _validate_game(raw: Any, base: dict[str, Any]) -> dict[str, Any]:
    allowed = set(base) | {"size", "komi", "lifeActivationTurn", "borderRuleGraceTurns", "repetitionRule"}
    raw = _section("game", raw, allowed)
    game = dict(base)
    game.update(raw)
    if game.get("size") not in BOARD_SIZES or isinstance(game.get("size"), bool):
        raise ConfigError("game.size", f"must be one of {list(BOARD_SIZES)}, got {game.get('size')!r}")
    if not _is_num(game.get("komi")):
        raise ConfigError("game.komi", f"must be a finite number, got {game.get('komi')!r}")
    _int("game.lifeActivationTurn", game.get("lifeActivationTurn"), 1, 50)
    _int("game.borderRuleGraceTurns", game.get("borderRuleGraceTurns"), 0, 100)
    _choice("game.repetitionRule", game.get("repetitionRule"), REPETITION_RULES)
    return game


def _validate_openings(op: dict[str, Any], max_turns: int) -> dict[str, Any]:
    """Validate the ``openings`` section (Requirements 22.16, 22.17)."""
    enabled = _bool("openings.enabled", op["enabled"])
    path = op["libraryPath"]
    if not isinstance(path, str) or (enabled and not path.strip()):
        raise ConfigError("openings.libraryPath", f"must be a non-empty string when enabled, got {path!r}")
    share = _num("openings.openingShare", op["openingShare"], 0, 1)
    schedule = _choice("openings.schedule", op["schedule"], OPENING_SCHEDULES)
    floor = _num("openings.openingShareFloor", op["openingShareFloor"], 0, 1)
    if floor > share:
        raise ConfigError("openings.openingShareFloor", f"must not exceed openings.openingShare ({share})")
    decay = _int("openings.decayIterations", op["decayIterations"], 1)
    step = _int("openings.stepIteration", op["stepIteration"], 0)
    pr = op["plyRange"]
    if not isinstance(pr, (list, tuple)) or len(pr) != 2 or not all(_is_int(x) for x in pr):
        raise ConfigError("openings.plyRange", f"must be a pair of integers [min, max], got {pr!r}")
    if pr[0] < 1:
        raise ConfigError("openings.plyRange", f"minimum must be >= 1, got {pr[0]!r}")
    if pr[0] > pr[1]:
        raise ConfigError("openings.plyRange", f"minimum {pr[0]} must not exceed maximum {pr[1]}")
    if pr[1] >= max_turns:
        raise ConfigError("openings.plyRange", f"maximum {pr[1]} must be below maxTurns ({max_turns})")
    short = _int("openings.shortGamePlies", op["shortGamePlies"], 1)
    return {
        "enabled": enabled,
        "libraryPath": path,
        "openingShare": share,
        "schedule": schedule,
        "openingShareFloor": floor,
        "decayIterations": decay,
        "stepIteration": step,
        "plyRange": [int(pr[0]), int(pr[1])],
        "shortGamePlies": short,
    }


def _validate_lookahead(la: dict[str, Any]) -> dict[str, Any]:
    """Validate the ``lookahead`` section (Requirements 26.1, 26.2, 26.13, 26.14)."""
    start = _num("lookahead.temperatureStart", la["temperatureStart"], 0, lo_open=True)
    end = _num("lookahead.temperatureEnd", la["temperatureEnd"], 0, lo_open=True)
    if end > start:
        raise ConfigError("lookahead.temperatureEnd", f"must not exceed lookahead.temperatureStart ({start})")
    warm = la["warmStart"]
    if not isinstance(warm, dict):
        raise ConfigError("lookahead.warmStart", "must be an object")
    return {
        "searchRadius": _int("lookahead.searchRadius", la["searchRadius"], *RADIUS_RANGE),
        "maxCandidates": _int("lookahead.maxCandidates", la["maxCandidates"], *MAX_CANDIDATES_RANGE),
        "playMaxCandidates": _int("lookahead.playMaxCandidates", la["playMaxCandidates"], *MAX_CANDIDATES_RANGE),
        "temperatureStart": start,
        "temperatureEnd": end,
        "temperatureDecayIterations": _int("lookahead.temperatureDecayIterations", la["temperatureDecayIterations"], 1),
        "lambda": _num("lookahead.lambda", la["lambda"], 0, 1),
        "gamesPerIteration": _int("lookahead.gamesPerIteration", la["gamesPerIteration"], 1),
        "valueHidden": _int("lookahead.valueHidden", la["valueHidden"], 1, MAX_VALUE_HIDDEN),
        "blocks": _int("lookahead.blocks", la["blocks"], 0, MAX_BLOCKS),
        "channels": _int("lookahead.channels", la["channels"], 1, MAX_CHANNELS),
        "warmStart": {
            "method": _choice("lookahead.warmStart.method", warm["method"], WARM_START_METHODS),
            "steps": _int("lookahead.warmStart.steps", warm["steps"], 0),
            "games": _int("lookahead.warmStart.games", warm["games"], 1),
        },
    }


def open_share_at(cfg: dict[str, Any], iteration: int) -> float:
    """Opening_Share of absolute iteration ``iteration`` (Requirement 22.18).

    Linear: ``max(floor, share * (1 - i / decayIterations))``. Step: ``share`` below ``stepIteration``,
    ``floor`` from there on. Returns 0.0 when openings are disabled.
    """
    op = cfg["openings"] if "openings" in cfg else cfg
    if not op["enabled"]:
        return 0.0
    share, floor = op["openingShare"], op["openingShareFloor"]
    if op["schedule"] == "step":
        return float(share if iteration < op["stepIteration"] else floor)
    return float(max(floor, share * (1 - iteration / op["decayIterations"])))


def validate_config(
    raw: dict[str, Any],
    defaults: dict[str, Any] | None = None,
    game_defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge ``raw`` over the defaults, validate every field, and return the full config.

    Raises ``ConfigError`` naming the first invalid field. Inputs are not mutated.
    """
    if defaults is None:
        with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as handle:
            defaults = json.load(handle)
    if not isinstance(raw, dict):
        raise ConfigError("<root>", "config must be a JSON object")
    top_allowed = set(defaults)
    for key in raw:
        if key not in top_allowed:
            raise ConfigError(key, "unknown field")

    cfg: dict[str, Any] = copy.deepcopy(defaults)
    for key, value in raw.items():
        if isinstance(cfg[key], dict) and key != "game":
            if not isinstance(value, dict):
                raise ConfigError(key, "must be an object")
            for sub in value:
                if sub not in cfg[key]:
                    raise ConfigError(f"{key}.{sub}", "unknown field")
            if key == "lookahead" and isinstance(value.get("warmStart"), dict):
                value = dict(value)
                warm = _section("lookahead.warmStart", value["warmStart"], set(cfg[key]["warmStart"]))
                value["warmStart"] = {**cfg[key]["warmStart"], **warm}
            cfg[key].update(value)
        else:
            cfg[key] = value

    out: dict[str, Any] = {}
    out["seed"] = _int("seed", cfg["seed"], 0, 2**32 - 1)
    out["iterations"] = _int("iterations", cfg["iterations"], 1)
    out["trainer"] = _choice("trainer", cfg["trainer"], TRAINERS)
    out["trainingBudgetSeconds"] = _num("trainingBudgetSeconds", cfg["trainingBudgetSeconds"], 0, lo_open=True)
    base_game = game_defaults if game_defaults is not None else load_golden_default_game_config()
    out["game"] = _validate_game(cfg["game"], base_game)
    out["maxTurns"] = _int("maxTurns", cfg["maxTurns"], 2)
    out["passMinTurn"] = _int("passMinTurn", cfg["passMinTurn"], 0)
    if out["passMinTurn"] > out["maxTurns"]:
        raise ConfigError("passMinTurn", f"must not exceed maxTurns ({out['maxTurns']})")

    sp = cfg["selfPlay"]
    out["selfPlay"] = {
        "backend": _choice("selfPlay.backend", sp["backend"], BACKENDS),
        "compareBackends": _bool("selfPlay.compareBackends", sp["compareBackends"]),
        "gamesPerIteration": _int("selfPlay.gamesPerIteration", sp["gamesPerIteration"], 1),
        "gameBatchWidth": _int("selfPlay.gameBatchWidth", sp["gameBatchWidth"], 1),
        "tempEarly": _num("selfPlay.tempEarly", sp["tempEarly"], 0, lo_open=True),
        "tempMoves": _int("selfPlay.tempMoves", sp["tempMoves"], 0),
        "tempLate": _num("selfPlay.tempLate", sp["tempLate"], 0, lo_open=True),
        "resampleLimit": _int("selfPlay.resampleLimit", sp["resampleLimit"], 1),
        "nodeChunkGames": _int("selfPlay.nodeChunkGames", sp["nodeChunkGames"], 1),
    }

    net = cfg["network"]
    out["network"] = {
        "channels": _int("network.channels", net["channels"], 1, MAX_CHANNELS),
        "blocks": _int("network.blocks", net["blocks"], 0, MAX_BLOCKS),
    }

    tr = cfg["training"]
    out["training"] = {
        "batchSize": _int("training.batchSize", tr["batchSize"], 1),
        "replayWindow": _int("training.replayWindow", tr["replayWindow"], 1),
        "replayRatio": _num("training.replayRatio", tr["replayRatio"], 0, lo_open=True),
        "learningRate": _num("training.learningRate", tr["learningRate"], 0, lo_open=True),
        "weightDecay": _num("training.weightDecay", tr["weightDecay"], 0),
        "valueLossWeight": _num("training.valueLossWeight", tr["valueLossWeight"], 0),
        "entropyWeight": _num("training.entropyWeight", tr["entropyWeight"], 0),
        "gradClip": _num("training.gradClip", tr["gradClip"], 0, lo_open=True),
        "amp": _bool("training.amp", tr["amp"]),
        "normalizeAdvantages": _bool("training.normalizeAdvantages", tr["normalizeAdvantages"]),
        "logpFloor": _logp_floor("training.logpFloor", tr["logpFloor"]),
        "entropyWarn": _num("training.entropyWarn", tr["entropyWarn"], 0),
    }
    if out["training"]["replayWindow"] < out["training"]["batchSize"]:
        raise ConfigError("training.replayWindow", "must be at least training.batchSize")

    out["lookahead"] = _validate_lookahead(cfg["lookahead"])

    out["openings"] = _validate_openings(cfg["openings"], out["maxTurns"])

    rt = cfg["runtime"]
    out["runtime"] = {
        "device": _choice("runtime.device", rt["device"], DEVICES),
        "cpuThreads": _int("runtime.cpuThreads", rt["cpuThreads"], 1),
        "gpuMemoryLimitGB": _num("runtime.gpuMemoryLimitGB", rt["gpuMemoryLimitGB"], 0, lo_open=True),
        "checkpointMinutes": _num("runtime.checkpointMinutes", rt["checkpointMinutes"], 0, lo_open=True),
    }
    return out


def load_config(path: str | Path | None = None, game_defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load ``path`` (or just the defaults when ``None``) and return the validated config."""
    raw: dict[str, Any] = {}
    if path is not None:
        try:
            with Path(path).open("r", encoding="utf-8") as handle:
                raw = json.load(handle)
        except OSError as exc:
            raise ConfigError("<file>", f"cannot read {path}: {exc}") from exc
        except ValueError as exc:
            raise ConfigError("<file>", f"{path} is not valid JSON: {exc}") from exc
    return validate_config(raw, game_defaults=game_defaults)


def load_config_or_exit(path: str | Path | None = None) -> dict[str, Any]:
    """Like ``load_config`` but prints the message to stderr and exits non-zero on error."""
    try:
        return load_config(path)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(EXIT_INVALID_CONFIG)
