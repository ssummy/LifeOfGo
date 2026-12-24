"""Lookahead_Trainer (Requirement 26, design section 11, task 26.12).

``train.main`` dispatches here when the config has ``trainer: "lookahead"``. The class reuses the
infrastructure of ``train.Trainer`` (conformance gate, seeded openings and share schedule, budget stop,
OOM halving of ``gameBatchWidth``, checkpoints and resume, log files, exit codes) and replaces the parts
that differ:

- the network is an ``AfterstateValueNet`` (no policy head, no entropy term, no advantage);
- one iteration plays ``lookahead.gamesPerIteration`` games with ``lookahead.run`` (one-ply lookahead with
  softmax exploration) and appends one record per recorded network ply to the replay ring:
  the packed ``enc-v1`` afterstate encoding and its TD(lambda) target (``lookahead.td_lambda_targets``);
- training steps minimise the MSE between the network value (tanh) and the target with Adam, for
  ``ceil(newSamples * replayRatio / batchSize)`` steps per iteration;
- the exported artifact has kind ``afterstate-value`` and ``experimental`` true; the manifest search
  parameters are ``lookahead.searchRadius`` and ``lookahead.playMaxCandidates``.

Game_Batch width. The design (section 11) uses ``gameBatchWidth`` 64 for the lookahead trainer, because
the Afterstate_Batch holds ``width x (K + 1)`` boards. ``config.default.json`` keeps the policy trainer
default of 128, so this trainer plays with ``min(selfPlay.gameBatchWidth, LOOKAHEAD_MAX_WIDTH)``, and the
start event of the log records the width in use. Games do not depend on the width (Requirement 26.7).

Replay window. The design suggests ``training.replayWindow`` 60000 for this mode (TD targets from older
values go stale); the shared default stays 20000 for the policy trainer, so set it in the run config.
"""
from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np
import torch

import lookahead
import warmstart
from afterstate import AfterstateValueNet
from batched_selfplay import derive_seed
from data import ReplayRing, dtype_from_header
from export import ExportError, export_afterstate_artifact
from phase_times import PhaseTimes
from pyengine.encode import PACKED_BIT_PLANES, PACKED_SCALARS, bytes_per_bit_plane
from train import (
    EXIT_CONFIG,
    EXIT_OOM,
    EXIT_RUNTIME,
    GIB,
    SAMPLE_FIRST_GAME,
    SAMPLE_PLIES,
    SAMPLE_TRAIN_STEPS,
    SHORT_GAME_WARNING_FRACTION,
    TrainError,
    Trainer,
    _new_iter_stats,
    game_length_statistics,
    records_to_input,
    summarize_game_statistics,
)

LOOKAHEAD_MAX_WIDTH = 64


def lookahead_dtype(size: int) -> np.dtype:
    """Replay record: packed afterstate bits and scalars (``enc-v1``) and the TD(lambda) target."""
    bpp = bytes_per_bit_plane(size)
    spec = [
        ("bits", "uint8", PACKED_BIT_PLANES * bpp, 1),
        ("scalars", "float32", PACKED_SCALARS, 4),
        ("target", "float32", 1, 4),
    ]
    fields, offset = [], 0
    for name, type_, count, width in spec:
        fields.append({"name": name, "type": type_, "count": count, "offset": offset})
        offset += width * count
    return dtype_from_header({"fields": fields, "recordSize": offset})


def estimate_lookahead_memory(cfg: dict[str, Any], width: int | None = None) -> dict[str, int]:
    """Estimated peak GPU bytes of the lookahead trainer, by component.

    The Afterstate_Batch has ``rows * (K + 1)`` boards (candidates plus pass), each with a board, a hash
    table, per-game scalars and a ``points x points`` byte scratch; the forward pass holds
    ``entries * channels * points * 4 * 2`` activation bytes; training holds ``batch * channels * points * 4``
    for each saved tensor, doubled for gradients.
    """
    size = int(cfg["game"]["size"])
    n = size * size
    la = cfg["lookahead"]
    c = int(la["channels"])
    blocks = int(la["blocks"])
    hidden = int(la["valueHidden"])
    rows = int(cfg["selfPlay"]["gameBatchWidth"] if width is None else width)
    entries = rows * (int(la["maxCandidates"]) + 1)
    batch = int(cfg["training"]["batchSize"])
    saved = 3 + 6 * blocks
    params = 9 * 9 * c + 2 * c + blocks * (2 * 9 * c * c + 4 * c) + 2 * c * hidden + hidden + hidden + 1
    training = 2 * batch * c * n * 4 * saved + batch * 9 * n * 4
    game_batch = entries * (n + (int(cfg["maxTurns"]) + 1) * 16 + 64) + entries * n * n // 2
    inference = entries * c * n * 4 * 2 + entries * 9 * n * 4
    model = params * 4 * 4
    return {
        "training": training,
        "gameBatch": game_batch,
        "inference": inference,
        "model": model,
        "selfPlay": game_batch + inference,
        "total": training + game_batch + inference + model,
    }


class LookaheadTrainer(Trainer):
    def __init__(self, cfg: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(cfg, **kwargs)
        self.warm: dict[str, Any] = {"done": False, "steps": 0, "loss": None}
        self.width = min(self.width, LOOKAHEAD_MAX_WIDTH)
        if self.backend != "python-batched":
            raise TrainError(EXIT_CONFIG, "invalid config field 'selfPlay.backend': the lookahead trainer needs python-batched")

    # ------------------------------------------------------------ setup

    def games_per_iteration(self) -> int:
        return int(self.cfg["lookahead"]["gamesPerIteration"])

    def check_memory(self) -> dict[str, int]:
        est = estimate_lookahead_memory(self.cfg, self.width)
        limit = float(self.cfg["runtime"]["gpuMemoryLimitGB"]) * GIB
        if est["total"] > limit:
            batch_cause = est["selfPlay"] >= est["training"]
            setting = "selfPlay.gameBatchWidth or lookahead.maxCandidates" if batch_cause else "training.batchSize"
            raise TrainError(
                5,
                f"estimated GPU memory {est['total'] / GIB:.2f} GB is above runtime.gpuMemoryLimitGB "
                f"({self.cfg['runtime']['gpuMemoryLimitGB']}); reduce {setting} "
                f"(self-play {est['selfPlay'] / GIB:.2f} GB, training {est['training'] / GIB:.2f} GB), "
                "or lookahead.channels or lookahead.blocks",
            )
        return est

    def build(self) -> None:
        cfg = self.cfg
        la = cfg["lookahead"]
        if self.device.type == "cpu":
            torch.set_num_threads(int(cfg["runtime"]["cpuThreads"]))
            torch.use_deterministic_algorithms(True)
        torch.manual_seed(self.seed)
        self.net = AfterstateValueNet(int(la["channels"]), int(la["blocks"]), int(la["valueHidden"])).to(self.device)
        t = cfg["training"]
        self.opt = torch.optim.Adam(self.net.parameters(), lr=float(t["learningRate"]), weight_decay=float(t["weightDecay"]))
        self.scaler = None  # fp32 training: the network is small
        self.dtype = lookahead_dtype(self.size)
        self.ring = ReplayRing(int(t["replayWindow"]), self.dtype)

    # ------------------------------------------------------------ warm start (Requirement 28)

    def warm_method(self) -> str:
        return self.cfg["lookahead"]["warmStart"]["method"]

    def load_checkpoint(self) -> bool:
        loaded = super().load_checkpoint()
        recorded = (self.resume_meta or {}).get("warmStart")
        if isinstance(recorded, dict):
            self.warm = {"done": bool(recorded.get("done")), "steps": int(recorded.get("steps", 0)), "loss": recorded.get("loss")}
        return loaded

    def _meta(self, *, reset_iter: bool = False) -> dict[str, Any]:
        meta = super()._meta(reset_iter=reset_iter)
        if self.warm_method() != "off":  # with "off" the checkpoint is exactly what it was before the warm start existed
            meta["warmStart"] = dict(self.warm)
        return meta

    def before_selfplay(self) -> None:
        """Fit the network to Evo Bot data once, before the first self-play game; skipped on resume once done."""
        method = self.warm_method()
        if method == "off":
            return
        if self.warm["done"]:
            self.say(f"warm start {method}: already done (steps {self.warm['steps']}, loss {self.warm['loss']}), skipped")
            self.log({"event": "warmStart", "stage": "skipped", "method": method, **self.warm})
            return
        self.warm = warmstart.run_warm_start(self)
        self.save_checkpoint()  # records the completion before any self-play

    # ------------------------------------------------------------ self-play

    def _selfplay_unit(self, n: int) -> tuple[np.ndarray, dict[str, Any]]:
        start = time.perf_counter()
        res = lookahead.run(
            self.net, self._effective_cfg(), self.seed, self.iteration,
            device=self.device, mode="refill", first_game=self.games_done, num_games=n, width=self.width,
            phase_times=self.pt, openings=self.opening_states, open_share=self.share_at(self.iteration),
        )  # fmt: skip
        records = np.zeros(res.positions, dtype=self.dtype)
        if res.positions:
            records["bits"] = res.bits
            records["scalars"] = res.scalars
            records["target"] = res.target
        unit = {
            "games": res.games, "blackWins": res.black_wins, "whiteWins": res.white_wins, "draws": res.draws,
            "truncatedGames": res.truncated,
            "capacity": (res.positions / res.occupancy) if res.occupancy > 0 else 0.0,
            "forcedPasses": 0, "passRecords": 0,
            "valueSum": float(res.value.sum(dtype=np.float64)),
            "candidateSum": float(res.candidates.sum(dtype=np.float64)),
        }  # fmt: skip
        unit.update(game_length_statistics(
            res.game_total_plies, res.game_opening_plies, int(self.cfg["openings"]["shortGamePlies"])
        ))  # fmt: skip
        unit["seconds"] = time.perf_counter() - start
        return records, unit

    # ------------------------------------------------------------ training

    def value_loss(self, net: torch.nn.Module, records: np.ndarray) -> torch.Tensor:
        x, _ = records_to_input(records, self.size, self.device)
        target = torch.from_numpy(np.ascontiguousarray(records["target"])).to(self.device)
        return torch.mean((net(x).float() - target) ** 2)

    def train_step(self, step: int) -> dict[str, float]:
        t = self.cfg["training"]
        rng = np.random.Generator(np.random.PCG64(derive_seed(self.seed, self.iteration, step)))
        records = self.ring.sample(rng, int(t["batchSize"]))
        self.net.train()
        loss = self.value_loss(self.net, records)
        if not torch.isfinite(loss):
            raise TrainError(EXIT_RUNTIME, f"non-finite training loss at iteration {self.iteration}, step {step}")
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), float(t["gradClip"]))
        self.opt.step()
        return {"valueLoss": float(loss.detach())}

    def train_phase(self) -> bool:
        total = self.total_steps()
        while self.steps_done < total:
            with self.pt.phase("train"):
                terms = self.train_step(self.steps_done)
            s = self.stats
            s["trainSteps"] += 1
            s["valueLoss"] += terms["valueLoss"]
            s["loss"] += terms["valueLoss"]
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
        snap = dict(s)
        self.iteration += 1
        self.phase = "selfplay"
        self.games_done = 0
        self.steps_done = 0
        self.new_samples = 0
        self.iterations_this_run += 1
        self.save_checkpoint(reset_iter=True)
        self.stats = _new_iter_stats()
        game_stats = summarize_game_statistics(snap)
        known = snap["gameStatGames"] > 0
        peak = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None
        phases = self.pt.as_dict()
        record = {
            "event": "iteration",
            "trainer": "lookahead",
            "iteration": record_iteration,
            "games": snap["games"],
            "positions": pos,
            "openingShare": self.share_at(record_iteration),
            "openingGames": snap["openingGames"] if known else None,
            "temperature": lookahead.temperature(self.cfg["lookahead"], record_iteration),
            "meanGameLength": game_stats["meanGameLength"],
            "meanNetworkPlies": game_stats["meanNetworkPlies"] if known else pos / games,
            "shortGamePlies": int(self.cfg["openings"]["shortGamePlies"]),
            "shortGameFraction": game_stats["shortGameFraction"],
            "blackWinShare": snap["blackWins"] / games,
            "whiteWinShare": snap["whiteWins"] / games,
            "draws": snap["draws"],
            "truncatedGames": snap["truncatedGames"],
            "trainSteps": snap["trainSteps"],
            "valueLoss": snap["valueLoss"] / steps,
            "meanChosenValue": (snap["valueSum"] / pos) if pos else 0.0,
            "candidateCount": (snap["candidateSum"] / pos) if pos else 0.0,
            "wallSeconds": self.pt.total(),
            "elapsedSeconds": self.elapsed(),
            "phaseTimes": phases,
            "engineSeconds": phases["engineSeconds"],
            "inferenceSeconds": phases["inferenceSeconds"],
            "positionsPerSecond": (pos / sp_secs) if sp_secs > 0 else 0.0,
            "batchOccupancy": (pos / snap["capacity"]) if snap["capacity"] > 0 else None,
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
        self.pt.reset()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    # ------------------------------------------------------------ startup report

    def timed_sample(self) -> None:
        """Short timed lookahead self-play and training sample; prints the estimates."""
        cfg = self._effective_cfg()
        games = self.games_per_iteration()
        t = cfg["training"]
        batch_games = min(self.width, games)
        probe = copy.deepcopy(cfg)
        probe["maxTurns"] = SAMPLE_PLIES + 1
        net = copy.deepcopy(self.net)
        pt = PhaseTimes(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        res = lookahead.run(
            net, probe, self.seed, 0, device=self.device, mode="drain", first_game=SAMPLE_FIRST_GAME,
            num_games=batch_games, width=self.width, phase_times=pt,
        )  # fmt: skip
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        sp_secs = time.perf_counter() - start
        pos_per_sec = res.positions / sp_secs if sp_secs > 0 else 0.0
        self._check_peak_memory()
        step_secs = 0.0
        if res.positions:
            sample = np.zeros(res.positions, dtype=self.dtype)
            sample["bits"], sample["scalars"], sample["target"] = res.bits, res.scalars, res.target
            ring = ReplayRing(max(len(sample), 1), self.dtype)
            ring.append(sample)
            opt = torch.optim.Adam(net.parameters(), lr=float(t["learningRate"]))
            net.train()
            rng = np.random.Generator(np.random.PCG64(0))

            def one() -> None:
                loss = self.value_loss(net, ring.sample(rng, int(t["batchSize"])))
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
        report: dict[str, Any] = {
            "event": "estimate",
            "trainer": "lookahead",
            "samplePeakGpuMemoryBytes": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None,
            "estimatedGpuMemoryBytes": estimate_lookahead_memory(cfg, self.width)["total"],
            "gamesPerIteration": games,
            "maxTurns": int(cfg["maxTurns"]),
            "sampleSelfPlayPositionsPerSecond": pos_per_sec,
            "sampleTrainStepSeconds": step_secs,
            "estimatedSecondsPerIterationWorstCase": est_iter,
            "note": "worst case: every game runs to maxTurns; the sample includes device warm-up",
            "trainingBudgetSeconds": float(cfg["trainingBudgetSeconds"]),
            "estimatedWorstCaseTotalSeconds": est_iter * int(cfg["iterations"]),
        }
        if est_iter * int(cfg["iterations"]) > float(cfg["trainingBudgetSeconds"]):
            report["warning"] = "the worst-case estimate for the configured iterations is above the budget; the budget stop will end the run"
        self.say(
            f"lookahead self-play: {games} games per iteration, width {self.width}, maxTurns {cfg['maxTurns']}; "
            f"estimated {est_iter:.1f} s per iteration (worst case)"
        )
        self.log(report)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    # ------------------------------------------------------------ export

    def export(self) -> dict[str, Any]:
        cfg = self.cfg
        la = cfg["lookahead"]
        try:
            with self.pt.phase("export"):
                manifest = export_afterstate_artifact(
                    self.net, self.out_dir, radius=int(la["searchRadius"]), max_candidates=int(la["playMaxCandidates"]),
                    seed=self.seed, progress_unit="iteration", progress_count=self.iteration,
                    training_seconds=round(self.elapsed(), 3), pass_min_turn=int(cfg["passMinTurn"]),
                    supported_sizes=(self.size,),
                )  # fmt: skip
        except ExportError as exc:
            raise TrainError(EXIT_CONFIG, f"cannot export the model: {exc}") from exc
        return manifest


__all__ = ["LookaheadTrainer", "lookahead_dtype", "estimate_lookahead_memory", "LOOKAHEAD_MAX_WIDTH", "EXIT_OOM"]
