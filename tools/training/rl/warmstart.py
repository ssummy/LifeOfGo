"""Optional warm start of the Afterstate_Value_Network (Requirement 28, design section 11, task 26.13).

``lookahead.warmStart.method``:

- ``off`` (default): nothing happens and no Evo Bot file is read (Requirement 28.7).
- ``evo-outcomes``: Evo-versus-Evo games are played by Node on the TypeScript Engine with the shipped Evo Bot
  artifact (``src/warmstart/cli.ts``, seeds ``deriveSeed(seed, 0xFFFFFFFF, game)``). The network is fit for ``steps``
  Adam steps to the TD(lambda) targets of the chosen afterstates. The played value of a ply, which the lambda return
  bootstraps from, is Evo Bot's own evaluation of the move, squashed to the value range
  (``-tanh(score / s)`` for the player to move in the afterstate, exact ``-result`` for a terminal afterstate).
- ``evo-eval``: the same games, the network is fit to that squashed evaluation itself (Requirement 28.3).

``s`` is the standard deviation of the evaluations of the non-terminal afterstates (1 when it is not positive).
The orientation follows the network: the value is for the player to move in the afterstate, which is the
opponent of the mover whose evaluation Evo Bot computed, hence the minus sign.

The fit uses its own Adam optimizer (the optimizer of the self-play phase starts fresh) and samples batches with
``derive_seed(seed, 0xFFFFFFFF, step)``, so a run is reproducible from the Seed. Warm start records are not put
into the replay ring. The loss (mean squared error over all warm start records) is logged before and after the fit.
The completion is stored in the checkpoint as ``warmStart: {done, steps, loss}`` and the warm start is skipped on
resume.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from batched_selfplay import derive_seed
from data import SampleFormatError, parse_sample_file
from selfplay_node import CLI_ARGS, TRAINING_DIR, check_game_config

REPO_ROOT = TRAINING_DIR.parent.parent
DEFAULT_EVO_DIR = REPO_ROOT / "packages" / "client" / "public" / "models" / "evo-bot"
WARM_START_ITERATION = 0xFFFFFFFF
FLAG_TERMINAL = 2
FLAG_LAST_PLY = 4
EXPLORE = 0.1
EVAL_CHUNK = 1024
WARM_CLI_ARGS = ["--import", "tsx", "src/warmstart/cli.ts"]


class WarmStartError(RuntimeError):
    """The warm start cannot run (missing or invalid Evo Bot artifact, Node failure, bad sample file)."""


def check_evo_artifact(evo_dir: Path) -> dict[str, Any]:
    """Cheap pre-check of the Evo Bot artifact; names the offending file. The Node loader repeats the full checks."""
    import hashlib

    manifest_file = Path(evo_dir) / "manifest.json"
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except OSError as exc:
        raise WarmStartError(f"the warm start needs the Evo Bot artifact, but {manifest_file} cannot be read ({exc})") from exc
    except ValueError as exc:
        raise WarmStartError(f"the Evo Bot manifest {manifest_file} is not valid JSON ({exc})") from exc
    if not isinstance(manifest, dict) or manifest.get("kind") != "heuristic-weights":
        raise WarmStartError(f"the Evo Bot manifest {manifest_file} is not a heuristic-weights manifest")
    weights_file = Path(evo_dir) / str(manifest.get("weightsFile", "weights.bin"))
    try:
        data = weights_file.read_bytes()
    except OSError as exc:
        raise WarmStartError(f"the warm start needs the Evo Bot weights, but {weights_file} cannot be read ({exc})") from exc
    if hashlib.sha256(data).hexdigest() != manifest.get("sha256"):
        raise WarmStartError(f"the Evo Bot weights file {weights_file} does not match the SHA-256 of {manifest_file}")
    return manifest


def generate_games(
    cfg: dict[str, Any], evo_dir: Path, games: int, *, first_game: int = 0, timeout: float | None = 3600
) -> np.ndarray:
    """Play ``games`` Evo-versus-Evo games in Node and return the afterstate sample records (see ``games.ts``)."""
    with tempfile.TemporaryDirectory(prefix="gl-warmstart-") as tmp:
        out = Path(tmp) / "warm.bin"
        cmd = [
            "node", *WARM_CLI_ARGS,
            "--evo", str(Path(evo_dir).resolve()),
            "--out", str(out),
            "--seed", str(cfg["seed"]),
            "--first-game", str(first_game),
            "--games", str(games),
            "--board-size", str(cfg["game"]["size"]),
            "--max-turns", str(cfg["maxTurns"]),
            "--explore", repr(EXPLORE),
        ]  # fmt: skip
        try:
            proc = subprocess.run(cmd, cwd=TRAINING_DIR, capture_output=True, text=True, timeout=timeout, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise WarmStartError(f"cannot run the warm start game generator: {exc}") from exc
        if proc.returncode != 0:
            raise WarmStartError(
                f"the warm start game generator exited with status {proc.returncode} "
                f"(Evo Bot artifact {evo_dir}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        try:
            _, records = parse_sample_file(out.read_bytes())
        except (OSError, SampleFormatError) as exc:
            raise WarmStartError(f"unusable warm start sample file: {exc}") from exc
    return records


def build_targets(
    records: np.ndarray, method: str, lam: float, dtype: np.dtype
) -> tuple[np.ndarray, dict[str, Any]]:
    """Turn the Node records into ``(lookahead records, info)`` for ``evo-outcomes`` or ``evo-eval``. Pure."""
    from lookahead import td_lambda_targets

    if method not in ("evo-outcomes", "evo-eval"):
        raise ValueError(f"unknown warm start method {method!r}")
    n = len(records)
    flags = records["flags"].astype(np.int64)
    terminal = (flags & FLAG_TERMINAL) != 0
    score = records["temperature"].astype(np.float64)
    reward = records["reward"].astype(np.float64)
    live = score[~terminal]
    scale = float(live.std()) if live.size else 1.0
    if not np.isfinite(scale) or scale <= 1e-8:
        scale = 1.0
    value = np.where(terminal, -reward, -np.tanh(score / scale))  # for the player to move in the afterstate
    target = np.zeros(n, dtype=np.float64)
    ends = np.nonzero((flags & FLAG_LAST_PLY) != 0)[0].tolist()
    if not ends or ends[-1] != n - 1:
        ends.append(n - 1) if n else None
    start = 0
    games = 0
    for end in ends:
        sl = slice(start, end + 1)
        if method == "evo-eval":
            target[sl] = value[sl]
        else:
            target[sl] = td_lambda_targets(value[sl], float(reward[end]), lam)
        start = end + 1
        games += 1
    out = np.zeros(n, dtype=dtype)
    out["bits"] = records["bits"]
    out["scalars"] = records["scalars"]
    out["target"] = np.clip(target, -1.0, 1.0).astype(np.float32)
    return out, {"scale": scale, "games": games, "positions": n}


def dataset_loss(trainer: Any, records: np.ndarray) -> float:
    """Mean squared error of the current network over all records (no gradient, evaluation mode)."""
    was_training = trainer.net.training
    trainer.net.eval()
    total = 0.0
    try:
        with torch.no_grad():
            for i in range(0, len(records), EVAL_CHUNK):
                chunk = records[i : i + EVAL_CHUNK]
                total += float(trainer.value_loss(trainer.net, chunk)) * len(chunk)
    finally:
        trainer.net.train(was_training)
    return total / max(1, len(records))


def fit(trainer: Any, records: np.ndarray, steps: int) -> None:
    """``steps`` Adam steps on batches drawn with replacement under ``derive_seed(seed, 0xFFFFFFFF, step)``."""
    from train import EXIT_RUNTIME, TrainError

    t = trainer.cfg["training"]
    opt = torch.optim.Adam(trainer.net.parameters(), lr=float(t["learningRate"]), weight_decay=float(t["weightDecay"]))
    batch = int(t["batchSize"])
    trainer.net.train()
    for step in range(steps):
        rng = np.random.Generator(np.random.PCG64(derive_seed(trainer.seed, WARM_START_ITERATION, step)))
        sample = records[rng.integers(0, len(records), size=batch)]
        loss = trainer.value_loss(trainer.net, sample)
        if not torch.isfinite(loss):
            raise TrainError(EXIT_RUNTIME, f"non-finite warm start loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainer.net.parameters(), float(t["gradClip"]))
        opt.step()


def run_warm_start(trainer: Any, evo_dir: Path | None = None) -> dict[str, Any]:
    """Run the configured warm start on ``trainer`` and return ``{done, steps, loss}``."""
    from train import EXIT_CONFIG, TrainError

    ws = trainer.cfg["lookahead"]["warmStart"]
    method, steps, games = ws["method"], int(ws["steps"]), int(ws["games"])
    evo_dir = Path(evo_dir) if evo_dir is not None else DEFAULT_EVO_DIR
    try:
        check_game_config(trainer.cfg)
    except Exception as exc:  # ConfigError: the Node generator plays the Engine default only
        raise TrainError(EXIT_CONFIG, str(exc)) from exc
    try:
        check_evo_artifact(evo_dir)
    except WarmStartError as exc:
        raise TrainError(EXIT_CONFIG, str(exc)) from exc
    start = time.perf_counter()
    if steps == 0:
        trainer.say(f"warm start {method}: lookahead.warmStart.steps is 0, nothing to fit")
        trainer.log({"event": "warmStart", "stage": "end", "method": method, "steps": 0, "loss": None})
        return {"done": True, "steps": 0, "loss": None}
    try:
        raw = generate_games(trainer.cfg, evo_dir, games)
    except WarmStartError as exc:
        raise TrainError(EXIT_CONFIG, str(exc)) from exc
    if len(raw) == 0:
        raise TrainError(EXIT_CONFIG, f"the Evo Bot games in {evo_dir} produced no positions")
    records, info = build_targets(raw, method, float(trainer.cfg["lookahead"]["lambda"]), trainer.dtype)
    loss_start = dataset_loss(trainer, records)
    trainer.log({"event": "warmStart", "stage": "start", "method": method, "games": games, "steps": steps,
                 "positions": info["positions"], "scale": info["scale"], "loss": loss_start})  # fmt: skip
    trainer.say(f"warm start {method}: {info['positions']} positions from {games} games, loss {loss_start:.5f}")
    fit(trainer, records, steps)
    loss_end = dataset_loss(trainer, records)
    seconds = time.perf_counter() - start
    trainer.log({"event": "warmStart", "stage": "end", "method": method, "steps": steps, "loss": loss_end, "seconds": seconds})
    trainer.say(f"warm start {method}: loss {loss_start:.5f} -> {loss_end:.5f} after {steps} steps")
    return {"done": True, "steps": steps, "loss": loss_end}
