"""RL trainer orchestrator (Requirements 6.10, 6.14, 6.20 to 6.24, 6.27 to 6.31, 20.7).

    python train.py [--config cfg.json] [--run-dir DIR] [--checkpoint-dir DIR] [--out DIR]
                    [--resume] [--stop-after-iterations N]

One process owns the model, optimizer, self-play and replay ring. At start it runs the conformance
gate (skipped for the node-reference backend), the GPU memory estimate and a timed sample. Each
iteration plays ``selfPlay.gamesPerIteration`` games in units (a Game_Batch of ``gameBatchWidth``
games, or a Node chunk of ``nodeChunkGames``), appends the samples to the replay ring and runs
``ceil(newSamples * replayRatio / batchSize)`` on-policy training steps. The budget is checked after
each unit and each training step, so a stop finishes the current Game_Batch or step, writes a final
checkpoint, exports the Model_Artifact of the latest network and exits 0.

Loss (design section 4, "Training step"). For a record with action ``a``, temperature ``T``, reward ``z``:

    logits  = policy logits of the occupied-masked points, plus pass when the record's pass flag is set
    logp    = log_softmax(logits / T)[a]
    loss    = mean(-(z - v.detach()) * logp) + c_v * mean((v - z)^2) - c_e * mean(entropy)

Records whose action is not in that candidate set carry no policy information and are left out of the
policy and entropy terms (the value term still uses them). This happens for a forced pass: self-play
passes when no placement is legal before ``passMinTurn``, with the pass flag clear, so the masked
distribution has no valid action. The loss is computed in fp32 even under autocast.

Exit codes: 0 success or budget stop, 1 conformance failure, 2 invalid configuration, 3 checkpoint
problem, 4 repeated CUDA out-of-memory, 5 GPU memory limit exceeded, 6 other runtime failure.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import batched_selfplay
import checkpoint as ckpt
import selfplay_node
from batched_selfplay import derive_seed, sample_dtype
from config import GOLDEN_META_PATH, ConfigError, load_config, open_share_at
from conformance import run_golden_check
from data import ReplayRing
from export import ExportError, export_artifact
from model import PolicyValueNet
from openings import OpeningLibraryError, load_library
from phase_times import PhaseTimes
from pyengine.encode import PACKED_BIT_PLANES, PACKED_SCALARS, bytes_per_bit_plane, expand_packed

EXIT_OK = 0
EXIT_CONFORMANCE = 1
EXIT_CONFIG = 2
EXIT_CHECKPOINT = 3
EXIT_OOM = 4
EXIT_MEMORY = 5
EXIT_RUNTIME = 6

GIB = 1024**3
SAMPLE_PLIES = 20
SAMPLE_TRAIN_STEPS = 5
SAMPLE_FIRST_GAME = 1_000_000
SHORT_GAME_WARNING_FRACTION = 0.5
HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE.parent
DEFAULT_RUN_DIR = TRAINING_DIR / "runs" / "rl-bot"
DEFAULT_CHECKPOINT_DIR = TRAINING_DIR / "checkpoints" / "rl-bot"

# Config fields that may differ between the run that wrote a checkpoint and the run that resumes it.
RESUME_MAY_DIFFER = {
    "iterations",
    "trainingBudgetSeconds",
    "runtime.checkpointMinutes",
    "runtime.device",
    "runtime.cpuThreads",
    "runtime.gpuMemoryLimitGB",
    "selfPlay.gameBatchWidth",
    "selfPlay.compareBackends",
    "training.entropyWarn",  # changes only a log line (Requirement 23.14)
}

# `lookahead.*` fields that do not change the training data or the network (play-time value for the manifest).
LOOKAHEAD_RESUME_MAY_DIFFER = {"lookahead.playMaxCandidates"}


class TrainError(Exception):
    """A failure that ends the run with ``code`` and a message."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------- memory estimate


def estimate_gpu_memory(cfg: dict[str, Any], hidden: int = 32) -> dict[str, int]:
    """Estimated peak GPU bytes, by component (design section 4, "Budget, checkpoints and logging").

    - training activations: ``batch * channels * points * 4 * saved``, doubled for gradients, where
      ``saved`` counts the tensors autograd keeps (stem conv, BN, ReLU; six per residual block; heads);
    - GameBatch tensors: board, hash table ``[rows, maxTurns + 1, 2]`` int64, the per-game vectors and
      a ``rows x points x points`` byte scratch for legality masks;
    - inference activations: ``rows * channels * points * 4 * 2`` plus the 9-plane input;
    - network and optimizer: parameters (float32) times four (weights, gradients, Adam m and v).
    """
    size = int(cfg["game"]["size"])
    n = size * size
    c = int(cfg["network"]["channels"])
    blocks = int(cfg["network"]["blocks"])
    rows = int(cfg["selfPlay"]["gameBatchWidth"])
    batch = int(cfg["training"]["batchSize"])
    saved = 3 + 6 * blocks + 2
    params = 9 * 9 * c + c * 2 + blocks * (2 * 9 * c * c + 4 * c) + c + 1 + c + 1 + 2 * c * hidden + hidden + hidden + 1
    training = 2 * batch * c * n * 4 * saved + batch * 9 * n * 4
    game_batch = rows * (n + (int(cfg["maxTurns"]) + 1) * 16 + 64) + rows * n * n
    inference = rows * c * n * 4 * 2 + rows * 9 * n * 4
    model = params * 4 * 4
    return {
        "training": training,
        "gameBatch": game_batch,
        "inference": inference,
        "model": model,
        "selfPlay": game_batch + inference,
        "total": training + game_batch + inference + model,
    }


def check_memory_estimate(cfg: dict[str, Any]) -> dict[str, int]:
    """Raise ``TrainError`` naming the responsible setting when the estimate is above the limit."""
    est = estimate_gpu_memory(cfg)
    limit = float(cfg["runtime"]["gpuMemoryLimitGB"]) * GIB
    if est["total"] > limit:
        batch_cause = est["selfPlay"] >= est["training"]
        setting = "selfPlay.gameBatchWidth" if batch_cause else "training.batchSize"
        raise TrainError(
            EXIT_MEMORY,
            f"estimated GPU memory {est['total'] / GIB:.2f} GB is above runtime.gpuMemoryLimitGB "
            f"({cfg['runtime']['gpuMemoryLimitGB']}); reduce {setting} "
            f"(self-play {est['selfPlay'] / GIB:.2f} GB, training {est['training'] / GIB:.2f} GB), "
            "or network.channels or network.blocks",
        )
    return est


# ---------------------------------------------------------------- loss


def records_to_input(records: np.ndarray, size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand packed records to ``x [B, 9, size, size]``; also returns the record bit planes' occupancy mask."""
    b = len(records)
    bits = torch.from_numpy(np.ascontiguousarray(records["bits"])).view(b, PACKED_BIT_PLANES, bytes_per_bit_plane(size))
    scalars = torch.from_numpy(np.ascontiguousarray(records["scalars"])).view(b, PACKED_SCALARS)
    x = expand_packed(bits.to(device), scalars.to(device), size).view(b, 9, size, size)
    occupied = (x[:, 0] + x[:, 1]).reshape(b, size * size) > 0
    return x, occupied


def policy_value_loss(
    net: torch.nn.Module,
    records: np.ndarray,
    size: int,
    tcfg: dict[str, Any],
    device: torch.device,
    *,
    amp: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """On-policy loss of one batch. Returns ``(loss, terms)``; ``terms`` holds floats for the log."""
    b = len(records)
    n = size * size
    x, occupied = records_to_input(records, size, device)
    action = torch.from_numpy(records["action"].astype(np.int64)).to(device)
    z = torch.from_numpy(records["reward"].astype(np.float32)).to(device)
    temp = torch.from_numpy(records["temperature"].astype(np.float32)).to(device)
    pass_ok = torch.from_numpy((records["flags"] & batched_selfplay.SAMPLE_FLAG_PASS_ALLOWED) != 0).to(device)

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
        logits, pass_logit, v = net(x)
    # The loss and the masked softmax run in fp32 whatever the forward precision was.
    full = torch.cat([logits.reshape(b, n).float(), pass_logit.reshape(b, 1).float()], dim=1)
    v = v.float()

    cand = torch.cat([~occupied, pass_ok.unsqueeze(1)], dim=1)
    in_range = (action >= 0) & (action <= n)
    safe_action = action.clamp(0, n)
    valid = in_range & cand.gather(1, safe_action.unsqueeze(1)).squeeze(1)
    # Rows without a valid action get an all-true mask so that no -inf row reaches log_softmax.
    cand_safe = cand | ~valid.unsqueeze(1)
    scaled = (full / temp.clamp(min=batched_selfplay.MIN_TEMPERATURE).unsqueeze(1)).masked_fill(~cand_safe, float("-inf"))
    logsm = torch.log_softmax(scaled, dim=1)
    logp = logsm.gather(1, safe_action.unsqueeze(1)).squeeze(1)
    # Masked entries hold log 0 = -inf; zero them first, because 0 * -inf is NaN in the backward pass.
    logsm_finite = logsm.masked_fill(~cand_safe, 0.0)
    entropy = -(logsm_finite.exp() * logsm_finite).sum(dim=1)

    nvalid = valid.sum().clamp(min=1).to(torch.float32)
    adv = (z - v.detach())
    zeros = torch.zeros_like(logp)
    nvalid_int = int(valid.sum())
    # Mean and population standard deviation of the advantage over the valid records only (constants, no gradient).
    if nvalid_int > 0:
        adv_valid = adv[valid]
        adv_mean = adv_valid.mean()
        adv_std = (adv_valid - adv_mean).pow(2).mean().sqrt()
    else:
        adv_mean = adv.new_zeros(())
        adv_std = adv.new_zeros(())
    normalize = bool(tcfg["normalizeAdvantages"])
    floor = float(tcfg["logpFloor"])
    used_adv = (adv - adv_mean) / (adv_std + 1e-8) if normalize else adv
    # With fewer than 2 valid records the normalized advantage is not defined: the policy term is zero.
    policy_active = nvalid_int >= 2 or not normalize
    cut = valid & (used_adv < 0) & (logp < floor) if policy_active else torch.zeros_like(valid)
    logp_used = torch.where(used_adv < 0, torch.clamp(logp, min=floor), logp)
    if policy_active:
        policy_loss = -(torch.where(valid, used_adv * logp_used, zeros)).sum() / nvalid
    else:
        policy_loss = (logp * 0.0).sum()
    max_abs_adv = float(torch.where(valid, used_adv.abs(), zeros).max()) if (policy_active and nvalid_int > 0) else 0.0
    policy_bound = 0.0 if floor == float("-inf") else max_abs_adv * abs(floor)
    entropy_mean = torch.where(valid, entropy, torch.zeros_like(entropy)).sum() / nvalid
    value_loss = ((v - z) ** 2).mean()
    loss = policy_loss + float(tcfg["valueLossWeight"]) * value_loss - float(tcfg["entropyWeight"]) * entropy_mean
    terms = {
        "policyLoss": float(policy_loss.detach()),
        "valueLoss": float(value_loss.detach()),
        "entropy": float(entropy_mean.detach()),
        "loss": float(loss.detach()),
        "validFraction": float(valid.float().mean().detach()),
        "advMean": float(adv_mean),
        "advStd": float(adv_std),
        "policyCutFraction": float(cut.sum()) / max(nvalid_int, 1),
        "policyBound": policy_bound,
    }
    return loss, terms


# ---------------------------------------------------------------- helpers


def is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def check_resume_config(saved: dict[str, Any], current: dict[str, Any]) -> None:
    a, b = _flatten(saved), _flatten(current)
    a.setdefault("trainer", "policy")  # a checkpoint without `trainer` was written by the policy trainer
    b.setdefault("trainer", "policy")
    for key in ["trainer"] + sorted((set(a) | set(b)) - {"trainer"}):
        if key.startswith("lookahead."):
            # Only the data-changing fields matter, and only in lookahead mode (a policy run ignores the section).
            if b["trainer"] != "lookahead" or key in LOOKAHEAD_RESUME_MAY_DIFFER:
                continue
        elif key in RESUME_MAY_DIFFER or key.startswith("openings."):
            continue  # the openings section is compared by checkpoint.check_openings_resume
        if a.get(key) != b.get(key):
            raise TrainError(
                EXIT_CHECKPOINT,
                f"config field '{key}' is {b.get(key)!r}, but the checkpoint was written with {a.get(key)!r}",
            )


def entropy_warning(entropy: float, threshold: float, iteration: int) -> str | None:
    """The warning line for an iteration whose mean policy entropy is below the threshold, else None."""
    if entropy < threshold:
        return f"warning: iteration {iteration}: mean policy entropy {entropy:.4f} is below training.entropyWarn {threshold:.4f}"
    return None


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise TrainError(EXIT_CONFIG, "invalid config field 'runtime.device': CUDA was requested but is not available")
        return torch.device("cuda")
    if torch.cuda.is_available():
        return torch.device("cuda")
    print("warning: no CUDA GPU is available; training on the CPU (supported fallback, expect a much weaker model)", file=sys.stderr)
    return torch.device("cpu")


def _new_iter_stats() -> dict[str, Any]:
    return {
        "games": 0, "positions": 0, "blackWins": 0, "whiteWins": 0, "draws": 0, "truncatedGames": 0,
        "capacity": 0.0, "forcedPasses": 0, "passRecords": 0,
        "selfPlaySeconds": 0.0, "trainSteps": 0, "policyLoss": 0.0, "valueLoss": 0.0, "entropy": 0.0,
        "loss": 0.0, "validFraction": 0.0, "advMean": 0.0, "advStd": 0.0, "policyCutFraction": 0.0,
        "policyLossMin": None, "policyBound": 0.0, "wallSeconds": 0.0, "winStats": True,
        "phaseSeconds": {},
        "openingGames": 0, "gameStatGames": 0, "totalPlies": 0, "networkPlies": 0, "shortGames": 0,
        "valueSum": 0.0, "candidateSum": 0.0,  # lookahead trainer only
    }  # fmt: skip


def game_length_statistics(total_plies, opening_plies, short_game_plies: int) -> dict[str, int]:
    """Additive per-game counts for the log (Requirements 22.31, 22.32). Pure.

    ``total_plies`` are the Engine plies at the end of each game (opening plies included),
    ``opening_plies`` the plies that came from the Opening_Position (0 for the empty board). Network
    plies are the difference. Returns sums so that units of one iteration can be added.
    """
    total = [int(t) for t in total_plies]
    opening = [int(o) for o in opening_plies]
    if len(total) != len(opening):
        raise ValueError("total_plies and opening_plies must have the same length")
    return {
        "gameStatGames": len(total),
        "openingGames": sum(1 for o in opening if o > 0),
        "totalPlies": sum(total),
        "networkPlies": sum(t - o for t, o in zip(total, opening)),
        "shortGames": sum(1 for t in total if t < int(short_game_plies)),
    }


def summarize_game_statistics(counts: dict[str, Any]) -> dict[str, float | None]:
    """Means and the short-game fraction from the sums of ``game_length_statistics``."""
    n = int(counts["gameStatGames"])
    if n == 0:
        return {"meanGameLength": None, "meanNetworkPlies": None, "shortGameFraction": None}
    return {
        "meanGameLength": counts["totalPlies"] / n,
        "meanNetworkPlies": counts["networkPlies"] / n,
        "shortGameFraction": counts["shortGames"] / n,
    }


# ---------------------------------------------------------------- trainer


class Trainer:
    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        run_dir: Path,
        checkpoint_dir: Path,
        out_dir: Path,
        resume: bool = False,
        stop_after_iterations: int | None = None,
        log_stream=None,
    ) -> None:
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.out_dir = Path(out_dir)
        self.resume = resume
        self.stop_after = stop_after_iterations
        self.log_stream = log_stream if log_stream is not None else sys.stdout
        self.seed = int(cfg["seed"])
        self.size = int(cfg["game"]["size"])
        self.backend = cfg["selfPlay"]["backend"]
        self.device = resolve_device(cfg["runtime"]["device"])
        self.stop_requested = False
        self.stop_reason = ""

        # Position in the run.
        self.iteration = 0
        self.phase = "selfplay"
        self.games_done = 0
        self.steps_done = 0
        self.new_samples = 0
        self.train_step_total = 0
        self.stats = _new_iter_stats()
        self.width = int(cfg["selfPlay"]["gameBatchWidth"])
        self.oom_halvings = 0
        self.elapsed_prior = 0.0
        self.iterations_this_run = 0
        self.dirty = False
        self.opening_states = None
        self.opening_path: Path | None = None
        self.opening_sha: str | None = None
        self.resume_meta: dict[str, Any] | None = None

        self.pt = PhaseTimes(self.device)
        self.run_start = time.monotonic()
        self.last_checkpoint = time.monotonic()

    # ------------------------------------------------------------ logging

    def log(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, sort_keys=False)
        print(line, file=self.log_stream, flush=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def say(self, text: str) -> None:
        print(text, file=self.log_stream, flush=True)

    # ------------------------------------------------------------ setup

    def build(self) -> None:
        cfg = self.cfg
        if self.device.type == "cpu":
            torch.set_num_threads(int(cfg["runtime"]["cpuThreads"]))
            torch.use_deterministic_algorithms(True)
        torch.manual_seed(self.seed)
        self.net = PolicyValueNet(int(cfg["network"]["channels"]), int(cfg["network"]["blocks"])).to(self.device)
        t = cfg["training"]
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(t["learningRate"]), weight_decay=float(t["weightDecay"]))
        self.scaler = torch.cuda.amp.GradScaler() if (t["amp"] and self.device.type == "cuda") else None
        if t["amp"] and self.device.type != "cuda":
            self.say("warning: training.amp is ignored on the CPU")
        self.dtype = sample_dtype(self.size)
        self.ring = ReplayRing(int(t["replayWindow"]), self.dtype)

    def load_checkpoint(self) -> bool:
        try:
            loaded = ckpt.resume(self.checkpoint_dir)
        except ckpt.CheckpointError as exc:
            raise TrainError(EXIT_CHECKPOINT, str(exc)) from exc
        if loaded is None:
            raise TrainError(EXIT_CHECKPOINT, f"--resume was given, but {self.checkpoint_dir} has no LATEST checkpoint")
        meta, state, ring = loaded
        self.resume_meta = meta
        check_resume_config(meta.get("config", {}), self.cfg)
        if ring.dtype != self.dtype or ring.capacity != self.ring.capacity:
            raise TrainError(EXIT_CHECKPOINT, "checkpoint replay layout or training.replayWindow differs from the configuration")
        self.ring = ring
        self.net.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optimizer"])
        if self.scaler is not None and state.get("scaler"):
            self.scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["torchRng"])
        self.iteration = int(meta["iteration"])
        self.phase = meta["phase"]
        self.games_done = int(meta["gamesDone"])
        self.steps_done = int(meta["stepsDone"])
        self.new_samples = int(meta["newSamples"])
        self.train_step_total = int(meta["trainStep"])
        self.stats = {**_new_iter_stats(), **meta["iterStats"]}
        self.width = min(self.width, int(meta["gameBatchWidth"]))
        self.oom_halvings = int(meta["oomHalvings"])
        self.elapsed_prior = float(meta["elapsedSeconds"])
        self.pt.seconds.update(self.stats.get("phaseSeconds", {}))
        return True

    # ------------------------------------------------------------ seeded openings

    def share_at(self, iteration: int) -> float:
        return open_share_at(self.cfg, iteration)

    def library_file(self) -> Path:
        return (TRAINING_DIR / self.cfg["openings"]["libraryPath"]).resolve()

    def openings_record(self) -> dict[str, Any]:
        return ckpt.openings_record(
            self.opening_states is not None, self.opening_sha,
            copy.deepcopy(self.cfg["openings"]), str(self.opening_path) if self.opening_path else None,
        )  # fmt: skip

    def setup_openings(self) -> None:
        """Load the library when some remaining iteration has a positive share, then check the resume.

        Runs before the first self-play game. The library is not touched when the section is disabled
        or every remaining share is 0 (Requirement 22.25).
        """
        cfg = self.cfg
        total = int(cfg["iterations"])
        positive = any(self.share_at(i) > 0 for i in range(self.iteration, total))
        if positive:
            path = self.library_file()
            try:
                golden_meta = json.loads(GOLDEN_META_PATH.read_text(encoding="utf-8"))
                states = load_library(path, golden_meta, cfg["openings"], "cpu")
                sha = ckpt.file_sha256(path)
            except (OpeningLibraryError, ConfigError) as exc:
                raise TrainError(EXIT_CONFIG, f"cannot use the opening library: {exc}") from exc
            except OSError as exc:
                raise TrainError(EXIT_CONFIG, f"cannot read the golden meta.json {GOLDEN_META_PATH}: {exc}") from exc
            self.opening_states, self.opening_path, self.opening_sha = states, path, sha
            self.say(f"opening library {path}: {states.count} positions (SHA-256 {sha[:12]})")
        if self.resume_meta is not None:
            try:
                ckpt.check_openings_resume(self.resume_meta, ckpt.latest_checkpoint(self.checkpoint_dir).name, self.openings_record(), positive)
            except ckpt.CheckpointError as exc:
                raise TrainError(EXIT_CHECKPOINT, str(exc)) from exc

    def before_selfplay(self) -> None:
        """Hook that runs once after setup and resume, before any self-play (the warm start of the lookahead trainer)."""

    # ------------------------------------------------------------ time and stopping

    def elapsed(self) -> float:
        return self.elapsed_prior + (time.monotonic() - self.run_start)

    def budget_used(self) -> bool:
        return (time.monotonic() - self.run_start) >= float(self.cfg["trainingBudgetSeconds"])

    def stopping(self) -> bool:
        if self.stop_requested:
            self.stop_reason = self.stop_reason or "interrupt"
            return True
        if self.budget_used():
            self.stop_reason = self.stop_reason or "budget"
            return True
        return False

    # ------------------------------------------------------------ checkpoints

    def _meta(self, *, reset_iter: bool = False) -> dict[str, Any]:
        stats = _new_iter_stats() if reset_iter else dict(self.stats)
        if not reset_iter:
            stats["phaseSeconds"] = dict(self.pt.seconds)
        return {
            "seed": self.seed,
            "config": self.cfg,
            "iteration": self.iteration,
            "phase": self.phase,
            "gamesDone": self.games_done,
            "stepsDone": self.steps_done,
            "newSamples": self.new_samples,
            "trainStep": self.train_step_total,
            "iterStats": stats,
            "elapsedSeconds": self.elapsed(),
            "selfPlayBackend": self.backend,
            "gameBatchWidth": self.width,
            "oomHalvings": self.oom_halvings,
            "nextGameIndex": self.games_done,
            "openings": self.openings_record(),
        }

    def save_checkpoint(self, *, reset_iter: bool = False) -> Path:
        state = {
            "model": self.net.state_dict(),
            "optimizer": self.opt.state_dict(),
            "scaler": self.scaler.state_dict() if self.scaler is not None else None,
            "torchRng": torch.get_rng_state(),
        }
        meta = self._meta(reset_iter=reset_iter)
        with self.pt.phase("checkpoint"):
            path = ckpt.write_checkpoint(self.checkpoint_dir, ckpt.next_index(self.checkpoint_dir), state, self.ring, meta)
        self.last_checkpoint = time.monotonic()
        self.dirty = False
        return path

    def maybe_interval_checkpoint(self) -> None:
        if time.monotonic() - self.last_checkpoint >= float(self.cfg["runtime"]["checkpointMinutes"]) * 60:
            self.save_checkpoint()

    # ------------------------------------------------------------ self-play

    def _effective_cfg(self) -> dict[str, Any]:
        cfg = copy.deepcopy(self.cfg)
        cfg["selfPlay"]["gameBatchWidth"] = self.width
        return cfg

    def _selfplay_unit(self, n: int) -> tuple[np.ndarray, dict[str, Any]]:
        """Play ``n`` games starting at ``games_done``. Returns ``(records, per-unit stats)``."""
        start = time.perf_counter()
        if self.backend == "python-batched":
            res = batched_selfplay.run(
                self.net, self._effective_cfg(), self.seed, self.iteration,
                device=self.device, mode="refill", first_game=self.games_done, num_games=n, phase_times=self.pt,
                openings=self.opening_states, open_share=self.share_at(self.iteration),
            )  # fmt: skip
            records = res.samples
            unit = {
                "games": res.games, "blackWins": res.black_wins, "whiteWins": res.white_wins, "draws": res.draws,
                "truncatedGames": res.truncated,
                "capacity": (res.positions / res.occupancy) if res.occupancy > 0 else 0.0,
            }  # fmt: skip
            unit.update(game_length_statistics(
                res.game_total_plies, res.game_opening_plies, int(self.cfg["openings"]["shortGamePlies"])
            ))  # fmt: skip
        else:
            with self.pt.phase("export"):
                net_dir = self.run_dir / "nets" / f"iter-{self.iteration}"
                if not (net_dir / "manifest.json").is_file():
                    selfplay_node.export_net(self.net, net_dir, self.cfg, self.seed, self.iteration)
            with self.pt.phase("engine"):
                records = selfplay_node.run_chunk(net_dir, self.cfg, self.seed, self.iteration, self.games_done, n)
            unit = {"games": n, "blackWins": 0, "whiteWins": 0, "draws": 0, "truncatedGames": 0, "capacity": 0.0}
            self.stats["winStats"] = False
        pass_index = self.size * self.size
        pass_rec = records["action"] == pass_index
        unit["forcedPasses"] = int((pass_rec & ((records["flags"] & batched_selfplay.SAMPLE_FLAG_PASS_ALLOWED) == 0)).sum())
        unit["passRecords"] = int(pass_rec.sum())
        unit["seconds"] = time.perf_counter() - start
        return records, unit

    def _play_chunk(self) -> tuple[np.ndarray, dict[str, Any], int]:
        total = self.games_per_iteration()
        while True:
            unit_size = self.width if self.backend == "python-batched" else int(self.cfg["selfPlay"]["nodeChunkGames"])
            n = min(unit_size, total - self.games_done)
            try:
                records, unit = self._selfplay_unit(n)
                return records, unit, n
            except TrainError:
                raise
            except Exception as exc:  # noqa: BLE001 - classified below
                if not is_oom(exc):
                    raise
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                if self.oom_halvings >= 1 or self.width <= 1:
                    raise TrainError(
                        EXIT_OOM,
                        f"CUDA out of memory in self-play at selfPlay.gameBatchWidth {self.width} "
                        f"(already halved {self.oom_halvings} time(s)); the last checkpoint is kept",
                    ) from exc
                old = self.width
                self.width = max(1, old // 2)
                self.oom_halvings += 1
                self.log({"event": "oom-halving", "iteration": self.iteration, "oldGameBatchWidth": old, "newGameBatchWidth": self.width})

    def games_per_iteration(self) -> int:
        return int(self.cfg["selfPlay"]["gamesPerIteration"])

    def check_memory(self) -> dict[str, int]:
        return check_memory_estimate(self.cfg)

    def _check_peak_memory(self) -> None:
        if self.device.type != "cuda":
            return
        limit = float(self.cfg["runtime"]["gpuMemoryLimitGB"]) * GIB
        peak = torch.cuda.max_memory_allocated(self.device)
        if peak > limit:
            raise TrainError(
                EXIT_MEMORY,
                f"peak GPU memory {peak / GIB:.2f} GB exceeds runtime.gpuMemoryLimitGB "
                f"({self.cfg['runtime']['gpuMemoryLimitGB']}); reduce selfPlay.gameBatchWidth (now {self.width})",
            )

    def selfplay_phase(self) -> bool:
        """Play the remaining games of the iteration. Returns ``True`` when the run must stop."""
        total = self.games_per_iteration()
        while self.games_done < total:
            records, unit, n = self._play_chunk()
            with self.pt.phase("replay"):
                self.ring.append(records)
            s = self.stats
            for key in ("games", "blackWins", "whiteWins", "draws", "truncatedGames", "forcedPasses", "passRecords", "capacity"):
                s[key] += unit[key]
            for key in ("gameStatGames", "openingGames", "totalPlies", "networkPlies", "shortGames"):
                s[key] += unit.get(key, 0)  # the node-reference backend reports no per-game lengths
            for key in ("valueSum", "candidateSum"):
                s[key] += unit.get(key, 0.0)  # reported by the lookahead trainer only
            s["positions"] += len(records)
            s["selfPlaySeconds"] += unit["seconds"]
            self.games_done += n
            self.new_samples += len(records)
            self.dirty = True
            self._check_peak_memory()
            if self.games_done < total:
                self.maybe_interval_checkpoint()
                if self.stopping():
                    return True
        self.phase = "train"
        self.steps_done = 0
        self.dirty = True
        self.maybe_interval_checkpoint()
        return self.stopping()

    # ------------------------------------------------------------ training

    def total_steps(self) -> int:
        t = self.cfg["training"]
        return math.ceil(self.new_samples * float(t["replayRatio"]) / int(t["batchSize"]))

    def train_step(self, step: int) -> dict[str, float]:
        t = self.cfg["training"]
        rng = np.random.Generator(np.random.PCG64(derive_seed(self.seed, self.iteration, step)))
        records = self.ring.sample(rng, int(t["batchSize"]))
        self.net.train()
        loss, terms = policy_value_loss(self.net, records, self.size, t, self.device, amp=self.scaler is not None)
        if not torch.isfinite(loss):
            raise TrainError(EXIT_RUNTIME, f"non-finite training loss at iteration {self.iteration}, step {step}")
        self.opt.zero_grad(set_to_none=True)
        clip = float(t["gradClip"])
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), clip)
            self.scaler.step(self.opt)
            self.scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), clip)
            self.opt.step()
        return terms

    def train_phase(self) -> bool:
        total = self.total_steps()
        while self.steps_done < total:
            with self.pt.phase("train"):
                terms = self.train_step(self.steps_done)
            s = self.stats
            s["trainSteps"] += 1
            for key in ("policyLoss", "valueLoss", "entropy", "loss", "validFraction", "advMean", "advStd", "policyCutFraction"):
                s[key] += terms[key]
            # Extremes over the steps: the most negative policy loss and the largest bound (Requirement 23.11).
            s["policyLossMin"] = terms["policyLoss"] if s["policyLossMin"] is None else min(s["policyLossMin"], terms["policyLoss"])
            s["policyBound"] = max(s["policyBound"], terms["policyBound"])
            self.steps_done += 1
            self.train_step_total += 1
            self.dirty = True
            if self.steps_done < total:
                self.maybe_interval_checkpoint()
                if self.stopping():
                    return True
        return False

    # ------------------------------------------------------------ iteration end

    def finish_iteration(self) -> None:
        s = self.stats
        steps = max(1, s["trainSteps"])
        games = max(1, s["games"])
        pos = s["positions"]
        sp_secs = s["selfPlaySeconds"]
        record_iteration = self.iteration
        # Advance to the next iteration and checkpoint it before the log line, so that the line can
        # include the time the checkpoint took.
        s_snapshot = dict(s)
        self.iteration += 1
        self.phase = "selfplay"
        self.games_done = 0
        self.steps_done = 0
        self.new_samples = 0
        self.iterations_this_run += 1
        self.save_checkpoint(reset_iter=True)
        self.stats = _new_iter_stats()
        win_known = s_snapshot["winStats"]
        game_stats = summarize_game_statistics(s_snapshot)
        known = s_snapshot["gameStatGames"] > 0
        peak = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None
        phases = self.pt.as_dict()
        wall = self.pt.total()
        record = {
            "event": "iteration",
            "iteration": record_iteration,
            "games": s_snapshot["games"],
            "positions": pos,
            "openingShare": self.share_at(record_iteration),
            "openingGames": s_snapshot["openingGames"] if known else None,
            "meanGameLength": game_stats["meanGameLength"],
            "meanNetworkPlies": game_stats["meanNetworkPlies"] if known else pos / games,
            "shortGamePlies": int(self.cfg["openings"]["shortGamePlies"]),
            "shortGameFraction": game_stats["shortGameFraction"],
            "blackWinShare": (s_snapshot["blackWins"] / games) if win_known else None,
            "whiteWinShare": (s_snapshot["whiteWins"] / games) if win_known else None,
            "draws": s_snapshot["draws"] if win_known else None,
            "truncatedGames": s_snapshot["truncatedGames"],
            "forcedPassFraction": (s_snapshot["forcedPasses"] / pos) if pos else 0.0,
            "trainSteps": s_snapshot["trainSteps"],
            "policyLoss": s_snapshot["policyLoss"] / steps,
            "valueLoss": s_snapshot["valueLoss"] / steps,
            "entropy": s_snapshot["entropy"] / steps,
            "advMean": s_snapshot["advMean"] / steps,
            "advStd": s_snapshot["advStd"] / steps,
            "policyCutFraction": s_snapshot["policyCutFraction"] / steps,
            "policyLossMin": s_snapshot["policyLossMin"],
            "policyBound": s_snapshot["policyBound"],
            "loss": s_snapshot["loss"] / steps,
            "policyRecordFraction": s_snapshot["validFraction"] / steps,
            "wallSeconds": wall,
            "elapsedSeconds": self.elapsed(),
            "phaseTimes": phases,
            "positionsPerSecond": (pos / sp_secs) if sp_secs > 0 else 0.0,
            "batchOccupancy": (pos / s_snapshot["capacity"]) if s_snapshot["capacity"] > 0 else None,
            "inferenceFraction": (self.pt.seconds["inference"] / sp_secs) if sp_secs > 0 else 0.0,
            "peakGpuMemoryBytes": peak,
            "gameBatchWidth": self.width,
            "oomHalvings": self.oom_halvings,
            "selfPlayBackend": self.backend,
            "replaySize": len(self.ring),
        }
        self.log(record)
        fraction = game_stats["shortGameFraction"]
        if fraction is not None and fraction >= SHORT_GAME_WARNING_FRACTION:
            self.say(
                f"warning: iteration {record_iteration}: {fraction:.2f} of the games were shorter than "
                f"{record['shortGamePlies']} plies (opening share {record['openingShare']})"
            )
        warning = entropy_warning(record["entropy"], float(self.cfg["training"]["entropyWarn"]), record_iteration)
        if warning is not None:
            self.say(warning)
        self.pt.reset()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    # ------------------------------------------------------------ startup report

    def timed_sample(self) -> None:
        """Short timed self-play and training sample; prints the estimates (6.14, 6.24, 6.29)."""
        cfg = self._effective_cfg()
        sp = cfg["selfPlay"]
        games = int(sp["gamesPerIteration"])
        t = cfg["training"]
        batch_games = min(self.width, games)
        probe = copy.deepcopy(cfg)
        probe["maxTurns"] = SAMPLE_PLIES + 1
        net = copy.deepcopy(self.net)
        pt = PhaseTimes(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        sp_secs = pos_per_sec = 0.0
        sample_records = np.zeros(0, dtype=self.dtype)
        if self.backend == "python-batched":
            start = time.perf_counter()
            res = batched_selfplay.run(
                net, probe, self.seed, 0, device=self.device, mode="drain",
                first_game=SAMPLE_FIRST_GAME, num_games=batch_games, phase_times=pt,
            )  # fmt: skip
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            sp_secs = time.perf_counter() - start
            sample_records = res.samples
            pos_per_sec = len(sample_records) / sp_secs if sp_secs > 0 else 0.0
            self._check_peak_memory()
        else:
            probe_net = copy.deepcopy(self.net)
            pos_per_sec, sample_records = selfplay_node.time_positions_per_second(
                probe_net, cfg, self.seed, min(int(sp["nodeChunkGames"]), games), SAMPLE_PLIES + 1
            )
        step_secs = 0.0
        if len(sample_records):
            ring = ReplayRing(max(len(sample_records), 1), self.dtype)
            ring.append(sample_records)
            opt = torch.optim.Adam(net.parameters(), lr=float(t["learningRate"]))
            net.train()
            rng = np.random.Generator(np.random.PCG64(0))

            def one() -> None:
                loss, _ = policy_value_loss(net, ring.sample(rng, int(t["batchSize"])), self.size, t, self.device)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

            one()  # warm-up
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(SAMPLE_TRAIN_STEPS):
                one()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            step_secs = (time.perf_counter() - start) / SAMPLE_TRAIN_STEPS
            self._check_peak_memory()
        max_positions = games * int(cfg["maxTurns"])
        steps = math.ceil(max_positions * float(t["replayRatio"]) / int(t["batchSize"]))
        est_iter = (max_positions / pos_per_sec if pos_per_sec > 0 else 0.0) + steps * step_secs
        report = {
            "event": "estimate",
            "samplePeakGpuMemoryBytes": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None,
            "estimatedGpuMemoryBytes": estimate_gpu_memory(cfg)["total"],
            "gamesPerIteration": games,
            "maxTurns": int(cfg["maxTurns"]),
            "sampleSelfPlayPositionsPerSecond": pos_per_sec,
            "sampleTrainStepSeconds": step_secs,
            "estimatedSecondsPerIterationWorstCase": est_iter,
            "note": "worst case: every game runs to maxTurns; the sample includes device warm-up",
        }
        budget = float(cfg["trainingBudgetSeconds"])
        report["estimatedWorstCaseTotalSeconds"] = est_iter * int(cfg["iterations"])
        report["trainingBudgetSeconds"] = budget
        if est_iter * int(cfg["iterations"]) > budget:
            report["warning"] = "the worst-case estimate for the configured iterations is above the budget; the budget stop will end the run"
        if bool(sp["compareBackends"]) and self.backend == "python-batched":
            node_rate, _records = selfplay_node.time_positions_per_second(copy.deepcopy(self.net), cfg, self.seed, min(batch_games, 8), SAMPLE_PLIES + 1)
            report["nodePositionsPerSecond"] = node_rate
            report["speedRatioPythonOverNode"] = (pos_per_sec / node_rate) if node_rate > 0 else None
        self.say(
            f"self-play: {games} games per iteration, maxTurns {cfg['maxTurns']}; estimated "
            f"{est_iter:.1f} s per iteration (worst case)"
        )
        self.log(report)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    # ------------------------------------------------------------ main loop and export

    def export(self) -> dict[str, Any]:
        cfg = self.cfg
        try:
            with self.pt.phase("export"):
                manifest = export_artifact(
                    self.net, self.out_dir, seed=self.seed, progress_unit="iteration",
                    progress_count=self.iteration, training_seconds=round(self.elapsed(), 3),
                    pass_min_turn=int(cfg["passMinTurn"]), supported_sizes=(self.size,),
                )  # fmt: skip
        except ExportError as exc:
            raise TrainError(EXIT_CONFIG, f"cannot export the model: {exc}") from exc
        return manifest

    def run(self) -> int:
        cfg = self.cfg
        self.run_start = time.monotonic()  # the budget counts from the start of this run
        self.log({"event": "start", "seed": self.seed, "config": cfg, "device": str(self.device), "resume": self.resume})
        if self.backend == "python-batched":
            report = run_golden_check(self.device)
            self.say(f"conformance gate passed in {report['seconds']} s")
        else:
            selfplay_node.check_game_config(cfg)
            self.say("conformance gate skipped (node-reference backend)")
        if self.device.type == "cuda":
            est = self.check_memory()
            self.say(f"estimated GPU memory {est['total'] / GIB:.2f} GB of {cfg['runtime']['gpuMemoryLimitGB']} GB")
        self.build()
        if self.resume:
            self.load_checkpoint()
            self.log({"event": "resumed", "iteration": self.iteration, "phase": self.phase, "elapsedSeconds": self.elapsed_prior})
        elif ckpt.list_complete(self.checkpoint_dir):
            raise TrainError(EXIT_CHECKPOINT, f"{self.checkpoint_dir} already holds checkpoints; pass --resume or choose another --checkpoint-dir")
        self.setup_openings()
        self.before_selfplay()
        self.last_checkpoint = time.monotonic()
        self.timed_sample()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        total_iterations = int(cfg["iterations"])
        while self.iteration < total_iterations:
            if self.phase == "selfplay" and self.selfplay_phase():
                break
            if self.phase == "train" and self.train_phase():
                break
            self.finish_iteration()
            if self.stop_after is not None and self.iterations_this_run >= self.stop_after:
                self.stop_reason = "stop-after-iterations"
                break
            if self.iteration < total_iterations and self.stopping():
                break
        else:
            self.stop_reason = self.stop_reason or "iterations-complete"
        if self.dirty:
            self.save_checkpoint()
        manifest = self.export()
        self.log({
            "event": "finished", "reason": self.stop_reason or "iterations-complete", "iteration": self.iteration,
            "phase": self.phase, "elapsedSeconds": self.elapsed(), "artifactDir": str(self.out_dir),
            "weightsSha256": manifest["sha256"],
        })  # fmt: skip
        return EXIT_OK


# ---------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the RL Bot by self-play.")
    p.add_argument("--config", help="JSON config merged over config.default.json")
    p.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR), help="logs and node-reference nets")
    p.add_argument("--checkpoint-dir", default=str(DEFAULT_CHECKPOINT_DIR), help="the Training_Directory")
    p.add_argument("--out", help="exported artifact directory (default <run-dir>/artifact)")
    p.add_argument("--resume", action="store_true", help="continue from the LATEST checkpoint")
    p.add_argument("--stop-after-iterations", type=int, help="stop cleanly after this many iterations of this run")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    run_dir = Path(args.run_dir)
    trainer_class = Trainer
    if cfg["trainer"] == "lookahead":
        # Imported here because it subclasses Trainer. Under `python train.py` this module is `__main__`:
        # register it as `train` so that the subclass shares these classes and exceptions.
        sys.modules.setdefault("train", sys.modules[__name__])
        from lookahead_trainer import LookaheadTrainer

        trainer_class = LookaheadTrainer
    trainer = trainer_class(
        cfg, run_dir=run_dir, checkpoint_dir=Path(args.checkpoint_dir),
        out_dir=Path(args.out) if args.out else run_dir / "artifact",
        resume=args.resume, stop_after_iterations=args.stop_after_iterations,
    )  # fmt: skip

    def on_interrupt(_signum, _frame) -> None:
        trainer.stop_requested = True
        print("interrupt: finishing the current step, then checkpointing and exporting", file=sys.stderr)

    signal.signal(signal.SIGINT, on_interrupt)
    try:
        return trainer.run()
    except TrainError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        return exc.code
    except (ckpt.CheckpointError, selfplay_node.NodeSelfPlayError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CHECKPOINT if isinstance(exc, ckpt.CheckpointError) else EXIT_RUNTIME
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG


if __name__ == "__main__":
    sys.exit(main())
