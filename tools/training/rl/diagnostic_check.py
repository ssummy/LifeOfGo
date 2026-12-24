"""Diagnostic checker for a training run (Requirement 23.17).

    python diagnostic_check.py RUN_DIR_OR_LOG [--entropy-threshold 1.0] [--after-iteration 5]

Reads the per-iteration records of log.jsonl and prints, per iteration, entropy, policyLoss,
policyLossMin, policyBound and policyCutFraction. Then prints the entropy after iteration 5
(the record with iteration index 5, or the last record when the run is shorter), the range of
policyLoss, the largest policyCutFraction, and whether policyLossMin >= -policyBound held in
every iteration. Exits 1 when the entropy is below the threshold or the bound is violated,
2 when the log holds no iteration records.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BOUND_TOLERANCE = 1e-6


def read_iterations(path: Path) -> list[dict]:
    log = path / "log.jsonl" if path.is_dir() else path
    records: list[dict] = []
    for line in log.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("event") == "iteration":
            records.append(record)
    return records


def check(records: list[dict], threshold: float, after_iteration: int) -> tuple[list[str], bool]:
    """Return the report lines and whether every check passed."""
    lines: list[str] = []
    for r in records:
        lines.append(
            f"iteration {r['iteration']}: entropy {r['entropy']:.4f} policyLoss {r['policyLoss']:.4f} "
            f"policyLossMin {r['policyLossMin']} policyBound {r['policyBound']:.4f} "
            f"policyCutFraction {r['policyCutFraction']:.4f}"
        )
    chosen = next((r for r in records if r["iteration"] == after_iteration), records[-1])
    entropy = float(chosen["entropy"])
    losses = [float(r["policyLoss"]) for r in records]
    lines.append(f"entropy after iteration {chosen['iteration']}: {entropy:.4f} (threshold {threshold})")
    lines.append(f"policyLoss range: {min(losses):.4f} to {max(losses):.4f}")
    lines.append(f"largest policyCutFraction: {max(float(r['policyCutFraction']) for r in records):.4f}")
    violations = [
        r["iteration"]
        for r in records
        if r["policyLossMin"] is not None and float(r["policyLossMin"]) < -float(r["policyBound"]) - BOUND_TOLERANCE
    ]
    lines.append("policyLossMin >= -policyBound: " + ("every iteration" if not violations else f"VIOLATED at {violations}"))
    ok = entropy >= threshold and not violations
    lines.append("RESULT: " + ("pass" if ok else "FAIL"))
    return lines, ok


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Check the per-iteration log of a training run.")
    p.add_argument("path", help="run directory (holding log.jsonl) or a log file")
    p.add_argument("--entropy-threshold", type=float, default=1.0)
    p.add_argument("--after-iteration", type=int, default=5)
    args = p.parse_args(argv)
    records = read_iterations(Path(args.path))
    if not records:
        print("no iteration records found", file=sys.stderr)
        return 2
    lines, ok = check(records, args.entropy_threshold, args.after_iteration)
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
