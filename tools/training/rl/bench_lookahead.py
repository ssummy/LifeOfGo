"""Throughput benchmark of the lookahead self-play (Requirement 27, design section 11, task 26.3).

For every pair (B, K) of the grid, B games start from Opening_Library positions, replayed through the
Python_Engine, and are advanced by self-play with the default Afterstate_Value_Network. Each ply
generates the Afterstate_Batch (up to K candidates plus pass per game), evaluates the legal non-terminal
afterstates with one forward pass, and plays a sampled candidate. The table reports plies per second
(game plies), Afterstates per second, the seconds per batch step in Python_Engine work (candidates,
``applyAction``, encoding, move application) and in inference, the peak VRAM and the estimated games per
4 hours. The Throughput_Gate passes when the cell (default ``gameBatchWidth``, default training K)
reaches ``--min-games`` (2000). Exit status 3 when the gate fails.

Run from ``tools/training/rl``: ``python bench_lookahead.py [--device cuda]``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from afterstate import NO_CANDIDATE, AfterstateValueNet, afterstates, candidate_sets, encode_afterstates, with_pass
from config import GOLDEN_META_PATH, load_config
from openings import load_library
from phase_times import PhaseTimes
from pyengine.board import STATUS_PLAYING, GameBatch
from pyengine.rules import PASS, PLACE, apply_actions

HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE.parent
REPORT_DIR = TRAINING_DIR / "reports"
EXIT_GATE_FAILED = 3
SECONDS_4H = 14400
DEFAULT_B, DEFAULT_K, RADIUS = 64, 16, 2  # design section 11 training defaults
GRID_B, GRID_K = (32, 64, 128), (16, 32, 48)
LENGTHS = (150, 241)


def start_batch(states, b: int, cfg: dict, dev: torch.device, offset: int) -> GameBatch:
    """B games from the cached opening positions (cycling through the library from ``offset``)."""
    g = cfg["game"]
    batch = GameBatch.new(
        b, states.size, device=dev, komi=float(g["komi"]),
        life_activation_turn=int(g["lifeActivationTurn"]), max_turns=int(cfg["maxTurns"]),
    )
    idx = (torch.arange(b) + offset) % states.count
    ply = states.ply[idx].long()
    batch.board[:] = states.board[idx].to(dev)
    batch.to_move[:] = states.to_move[idx].to(dev)
    batch.turn[:] = states.turn[idx].to(dev)
    batch.passes[:] = states.passes[idx].to(dev)
    batch.status[:] = states.status[idx].to(dev)
    batch.winner[:] = 0
    batch.n_hist[:] = states.n_hist[idx].to(dev)
    batch.hash_table[:] = 0
    rows = states.hash_table.shape[1]
    batch.hash_table[:, :rows] = states.hash_table[idx].to(dev)[:, : batch.hash_table.shape[1]]
    del ply
    return batch


@torch.no_grad()
def advance(net, batch: GameBatch, k: int, steps: int, pass_min: int, pt: PhaseTimes, gen: torch.Generator) -> dict:
    """Play ``steps`` plies of lookahead self-play. Returns counts for the games active at each ply."""
    dev = batch.device
    n = batch.board.shape[1]
    b = batch.batch
    game_plies = rows_applied = evaluated = 0
    ply_sum = 0
    for _ in range(steps):
        with pt.phase("engine"):
            active = batch.status == STATUS_PLAYING
            if not bool(active.any()):
                break
            a = int(active.sum())
            cands = with_pass(candidate_sets(batch, RADIUS, k), n)
            cands = torch.where(active.unsqueeze(1), cands, torch.full_like(cands, NO_CANDIDATE))
            after = afterstates(batch, cands)
            pass_ok = (batch.turn.long() >= pass_min).unsqueeze(1)
            is_pass = cands == n
            usable = after.legal & ~(is_pass & ~pass_ok)
            need_eval = (usable & ~after.terminal).reshape(-1)
            x = encode_afterstates(after, need_eval)
        with pt.phase("inference"):
            v = net(x)
        with pt.phase("engine"):
            score = torch.full(cands.shape, float("-inf"), device=dev)
            flat = score.view(-1)
            flat[need_eval.nonzero(as_tuple=True)[0]] = -v.double().float()
            score = flat.view(cands.shape)
            score = torch.where(usable & after.terminal, after.mover_result * 2.0, score)  # terminal rules
            noise = -torch.log(-torch.log(torch.rand(score.shape, generator=gen, device=dev).clamp(1e-9, 1 - 1e-9)))
            pick = (score / 0.3 + noise).masked_fill(~torch.isfinite(score), float("-inf")).argmax(dim=1)
            any_ok = torch.isfinite(score).any(dim=1)
            chosen = cands.gather(1, pick.unsqueeze(1)).squeeze(1)
            chosen = torch.where(any_ok, chosen, torch.full_like(chosen, n))  # nothing usable: pass
            kind = torch.where(chosen == n, torch.full_like(chosen, PASS), torch.full_like(chosen, PLACE))
            point = torch.where(chosen == n, torch.zeros_like(chosen), chosen)
            apply_actions(batch, kind, point, active=active)
            game_plies += a
            rows_applied += int((cands != NO_CANDIDATE).sum())
            evaluated += int(need_eval.sum())
            ply_sum += int(batch.turn[active].sum())
    return {"gamePlies": game_plies, "rowsApplied": rows_applied, "evaluated": evaluated,
            "meanTurn": ply_sum / max(game_plies, 1)}


def run_cell(net, states, cfg, dev, b: int, k: int, steps: int, seed: int) -> dict:
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    batch = start_batch(states, b, cfg, dev, offset=0)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    pt = PhaseTimes(dev)
    t0 = time.perf_counter()
    counts = advance(net, batch, k, steps, int(cfg["passMinTurn"]), pt, gen)
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0.0
    eng, inf = pt.seconds["engine"], pt.seconds["inference"]
    plies_s = counts["gamePlies"] / wall
    return {
        "B": b, "K": k, "steps": steps, "wallSeconds": wall,
        "gamePlies": counts["gamePlies"], "meanTurn": counts["meanTurn"],
        "pliesPerSecond": plies_s,
        "afterstatesPerSecond": counts["rowsApplied"] / wall,
        "evaluatedPerSecond": counts["evaluated"] / wall,
        "engineSecondsPerStep": eng / steps, "inferenceSecondsPerStep": inf / steps,
        "enginePerGamePly": eng / counts["gamePlies"], "inferencePerGamePly": inf / counts["gamePlies"],
        "engineShare": eng / (eng + inf), "peakVramMiB": peak,
        "gamesPer4h": {str(n): plies_s * SECONDS_4H / n for n in LENGTHS},
    }


def markdown(report: dict) -> str:
    rows = ["| B | K | plies/s | afterstates/s | evaluated/s | engine s/step | inference s/step | engine share | peak VRAM MiB | games/4h @150 | games/4h @241 |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in report["cells"]:
        rows.append(
            f"| {c['B']} | {c['K']} | {c['pliesPerSecond']:.1f} | {c['afterstatesPerSecond']:.0f} | {c['evaluatedPerSecond']:.0f} | "
            f"{c['engineSecondsPerStep']:.4f} | {c['inferenceSecondsPerStep']:.4f} | {c['engineShare']:.0%} | {c['peakVramMiB']:.0f} | "
            f"{c['gamesPer4h']['150']:.0f} | {c['gamesPer4h']['241']:.0f} |"
        )
    gate = report["gate"]
    lines = [
        "# Lookahead throughput benchmark", "",
        f"Device: {report['device']} ({report['deviceName']}). Network: {report['network']}. "
        f"Start: opening library positions (plies {report['plyRange']}), {report['steps']} plies advanced per cell, "
        f"mean engine turn during the timed plies in the table cells {report['meanTurnRange']}. Candidate radius {RADIUS}; pass is an extra candidate.", "",
        *rows, "",
        f"Throughput_Gate: at (B={gate['B']}, K={gate['K']}) estimated {gate['games4h150']:.0f} games per 4 h at 150 plies "
        f"(minimum {gate['minGames']}): **{'PASS' if gate['passed'] else 'FAIL'}**.",
        f"Largest passing cell (by B x K, ties by K): {gate['largestPassing'] or 'none'}.",
        f"Passing cells at 150 plies: {gate['passingCells'] or 'none'}.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=30, help="plies advanced per cell")
    ap.add_argument("--min-games", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--default-b", type=int, default=DEFAULT_B)
    ap.add_argument("--default-k", type=int, default=DEFAULT_K)
    ap.add_argument("--out", default=str(REPORT_DIR / "lookahead-throughput"))
    args = ap.parse_args(argv)

    cfg = load_config(None)
    dev = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                       ("cpu" if args.device == "auto" else args.device))
    meta = json.loads(GOLDEN_META_PATH.read_text(encoding="utf-8"))
    lib = (TRAINING_DIR / cfg["openings"]["libraryPath"]).resolve()
    states = load_library(lib, meta, cfg["openings"], "cpu")
    print(f"device {dev}; library {lib.name}: {states.count} positions, plies "
          f"{int(states.ply.min())}..{int(states.ply.max())}", flush=True)

    torch.manual_seed(args.seed)
    net = AfterstateValueNet().to(dev).eval()
    warm = run_cell(net, states, cfg, dev, 32, 16, 3, args.seed)  # kernel warm-up, discarded
    del warm

    cells = []
    for b in GRID_B:
        for k in GRID_K:
            c = run_cell(net, states, cfg, dev, b, k, args.steps, args.seed)
            cells.append(c)
            print(f"B={b:3d} K={k:2d} plies/s={c['pliesPerSecond']:8.1f} afterstates/s={c['afterstatesPerSecond']:9.0f} "
                  f"engine={c['engineSecondsPerStep']:.4f}s inf={c['inferenceSecondsPerStep']:.4f}s "
                  f"vram={c['peakVramMiB']:.0f}MiB games/4h@150={c['gamesPer4h']['150']:.0f}", flush=True)

    passing = [c for c in cells if c["gamesPer4h"]["150"] >= args.min_games]
    best = max(passing, key=lambda c: (c["B"] * c["K"], c["K"]), default=None)
    default = next((c for c in cells if c["B"] == args.default_b and c["K"] == args.default_k), None)
    if default is None:
        default = run_cell(net, states, cfg, dev, args.default_b, args.default_k, args.steps, args.seed)
    passed = default["gamesPer4h"]["150"] >= args.min_games
    gate = {
        "B": args.default_b, "K": args.default_k, "minGames": args.min_games,
        "games4h150": default["gamesPer4h"]["150"], "games4h241": default["gamesPer4h"]["241"], "passed": passed,
        "largestPassing": {"B": best["B"], "K": best["K"]} if best else None,
        "passingCells": [{"B": c["B"], "K": c["K"]} for c in passing],
    }
    turns = [c["meanTurn"] for c in cells]
    report = {
        "device": str(dev), "deviceName": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "network": "AfterstateValueNet 2 blocks x 16 channels, hidden 32", "steps": args.steps,
        "plyRange": cfg["openings"]["plyRange"], "meanTurnRange": [round(min(turns)), round(max(turns))],
        "torch": torch.__version__, "cells": cells, "gate": gate,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    text = markdown(report)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)
    if not passed:
        print(f"THROUGHPUT GATE FAILED at B={args.default_b}, K={args.default_k}; largest passing cell: "
              f"{gate['largestPassing'] or 'none'}", file=sys.stderr)
        return EXIT_GATE_FAILED
    return 0


if __name__ == "__main__":
    sys.exit(main())
