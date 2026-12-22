"""node-reference self-play backend (Requirements 6.27, 6.29).

``generate`` exports the current network as a Model_Artifact (which also cross-checks the artifact
format), runs ``node --import tsx src/selfplay/cli.ts`` for one chunk of games on the TypeScript
Engine, and returns the records of the sample file. The samples of a game depend on the seed, the
iteration, the game index and the network only, not on the number of Node workers (Requirement 6.13).

The Node CLI plays the Engine ``DEFAULT_CONFIG`` with the configured board size, so ``check_game_config``
rejects any other game override for this backend.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config import ConfigError, load_golden_default_game_config, open_share_at
from data import SampleFormatError, parse_sample_file
from export import export_artifact

TRAINING_DIR = Path(__file__).resolve().parent.parent
CLI_ARGS = ["--import", "tsx", "src/selfplay/cli.ts"]


class NodeSelfPlayError(RuntimeError):
    """The Node process failed or wrote an unusable sample file."""


def check_game_config(cfg: dict[str, Any]) -> None:
    """The Node CLI only takes the board size; every other game field must be the Engine default."""
    base = load_golden_default_game_config()
    for key, value in cfg["game"].items():
        if key != "size" and base.get(key) != value:
            raise ConfigError(
                f"game.{key}",
                f"the node-reference backend plays the Engine default ({base.get(key)!r}), got {value!r}",
            )


def export_net(net: torch.nn.Module, out_dir: Path, cfg: dict[str, Any], seed: int, progress: int = 0) -> None:
    """Write the network as an artifact into ``out_dir`` (replaced when it exists)."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    export_artifact(
        net,
        out_dir,
        seed=seed,
        progress_count=progress,
        pass_min_turn=int(cfg["passMinTurn"]),
        supported_sizes=(int(cfg["game"]["size"]),),
    )


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def run_chunk(
    net_dir: Path,
    cfg: dict[str, Any],
    seed: int,
    iteration: int,
    first_game: int,
    games: int,
    *,
    workers: int | None = None,
    max_turns: int | None = None,
    timeout: float | None = 3600,
) -> np.ndarray:
    """Play ``games`` games with the exported network in ``net_dir`` and return the sample records."""
    sp = cfg["selfPlay"]
    with tempfile.TemporaryDirectory(prefix="gl-selfplay-") as tmp:
        out = Path(tmp) / "samples.bin"
        cmd = [
            "node",
            *CLI_ARGS,
            "--net", str(Path(net_dir).resolve()),
            "--out", str(out),
            "--seed", str(seed),
            "--iteration", str(iteration),
            "--first-game", str(first_game),
            "--chunk-games", str(games),
            "--workers", str(min(workers or default_workers(), games)),
            "--board-size", str(cfg["game"]["size"]),
            "--max-turns", str(max_turns if max_turns is not None else cfg["maxTurns"]),
            "--temp-early", str(sp["tempEarly"]),
            "--temp-moves", str(sp["tempMoves"]),
            "--temp-late", str(sp["tempLate"]),
        ]  # fmt: skip
        op = cfg.get("openings")
        share = open_share_at(cfg, iteration) if op and op.get("enabled") else 0.0
        if share > 0:  # share 0 or no library: the CLI path is unchanged and the library is not read
            cmd += [
                "--openings", str((TRAINING_DIR / op["libraryPath"]).resolve()),
                "--opening-share", repr(float(share)),
                "--opening-min-ply", str(op["plyRange"][0]),
                "--opening-max-ply", str(op["plyRange"][1]),
            ]  # fmt: skip
        try:
            proc = subprocess.run(
                cmd, cwd=TRAINING_DIR, capture_output=True, text=True, timeout=timeout, check=False
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise NodeSelfPlayError(f"cannot run the Node self-play CLI: {exc}") from exc
        if proc.returncode != 0:
            raise NodeSelfPlayError(
                f"Node self-play exited with status {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
            )
        try:
            _, records = parse_sample_file(out.read_bytes())
        except (OSError, SampleFormatError) as exc:
            raise NodeSelfPlayError(f"unusable sample file: {exc}") from exc
    return records


def generate(
    net: torch.nn.Module,
    cfg: dict[str, Any],
    seed: int,
    iteration: int,
    first_game: int,
    games: int,
    work_dir: Path,
    *,
    progress: int = 0,
) -> np.ndarray:
    """Export ``net`` into ``work_dir/iter-<iteration>`` (once) and play one chunk."""
    net_dir = work_dir / f"iter-{iteration}"
    if not (net_dir / "manifest.json").is_file():
        export_net(net, net_dir, cfg, seed, progress)
    return run_chunk(net_dir, cfg, seed, iteration, first_game, games)


def time_positions_per_second(
    net: torch.nn.Module, cfg: dict[str, Any], seed: int, games: int, max_turns: int
) -> tuple[float, np.ndarray]:
    """Timed sample: ``(positions per second, records)``. The time includes Node start-up and the export."""
    with tempfile.TemporaryDirectory(prefix="gl-selfplay-timing-") as tmp:
        net_dir = Path(tmp) / "net"
        export_net(net, net_dir, cfg, seed)
        start = time.perf_counter()
        records = run_chunk(net_dir, cfg, seed, 0, 1_000_000, games, max_turns=max_turns)
        seconds = time.perf_counter() - start
    return (len(records) / seconds if seconds > 0 else 0.0), records
