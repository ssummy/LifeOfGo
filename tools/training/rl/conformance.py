"""Startup conformance gate for the Python engine (Requirements 6.30, 19.9, 19.10).

``run_golden_check()`` compares ``pyengine`` with the golden vectors that the TypeScript
generator wrote from the source-of-truth Engine. It runs before the first self-play game and
exits non-zero, naming the failed check and the first diverging case, on any mismatch.

Checks, in order:

1. ``golden-files``      all six files load and the counts in ``meta.json`` match them.
2. ``engine-version``    ``meta.engineVersion`` equals the hash of the current Engine sources.
3. ``encoding-version``  ``meta.encodingVersion`` equals the version of ``pyengine.encode``.
4. ``packed-layout``     ``meta.packedLayout`` equals ``pyengine.encode.PACKED_LAYOUT``.
5. ``targeted-cases``    every targeted case: outcomes, traces, superko history, legal masks.
6. ``golden-games``      the first ``GATE_GAMES`` games, ply by ply, with rejected proposals
                         (which exercises superko accept/reject) and the final area score.
7. ``encoder-vectors``   every encoder vector, bit for bit.
8. ``opening-vectors``   every opening vector replayed from its move list: board, side to move,
                         turn, passes, status, superko hash history and legal mask (Requirement 22.14).

CLI: ``python conformance.py [--device cpu|cuda]``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import torch

from openings import replay_positions
from pyengine.board import BLACK, WHITE, GameBatch, get_tables, position_key_hash
from pyengine.encode import (
    ENC_V1_VERSION,
    PACKED_LAYOUT,
    EncodingVersionMismatch,
    bytes_per_bit_plane,
    check_encoding_version,
    encode_expanded,
    encode_packed,
)
from pyengine.legal import legal_mask_full
from pyengine.rules import (
    INACTIVE,
    PASS,
    PLACE,
    REASON_NAMES,
    RESIGN,
    WINNER_BLACK,
    WINNER_DRAW,
    WINNER_NONE,
    WINNER_WHITE,
    apply_actions,
)
from pyengine.score import area_score

GATE_GAMES = 200
GOLDEN_NAMES = ("meta", "cases", "games", "encoder", "artifact", "openings")

_HERE = Path(__file__).resolve().parent
DEFAULT_GOLDEN_DIR = _HERE.parent / "fixtures" / "golden"
DEFAULT_ENGINE_SRC = _HERE.parents[2] / "packages" / "engine" / "src"

_TEAM = {"black": 1, "white": 2}
_WINNER = {"black": WINNER_BLACK, "white": WINNER_WHITE, "draw": WINNER_DRAW}
_KIND = {"place": PLACE, "pass": PASS, "resign": RESIGN}


class ConformanceFailure(Exception):
    """A failed check. ``check`` names the check, ``case`` the first diverging case."""

    def __init__(self, check: str, case: str, detail: str = "") -> None:
        self.check = check
        self.case = case
        self.detail = detail
        text = f"conformance check '{check}' failed at {case}"
        super().__init__(f"{text}: {detail}" if detail else text)


def _expect(cond: bool, check: str, case: str, detail: str) -> None:
    if not cond:
        raise ConformanceFailure(check, case, detail)


# ------------------------------------------------------------------ versions and layout


def compute_engine_version(engine_src: Path = DEFAULT_ENGINE_SRC) -> str:
    """Same hash as ``computeEngineVersion`` in ``src/golden/generate.ts``."""
    if not engine_src.is_dir():
        raise ConformanceFailure("engine-version", str(engine_src), "Engine source directory not found")
    names = sorted(n.name for n in engine_src.iterdir() if n.name.endswith(".ts") and not n.name.endswith(".test.ts"))
    parts = []
    for name in names:
        text = (engine_src / name).read_text(encoding="utf-8").replace("\r\n", "\n")
        parts.append(f"{name}\n{text}\n")
    return hashlib.sha256("".join(parts).encode("utf-8")).hexdigest()


def _load_golden(golden_dir: Path) -> dict[str, Any]:
    golden: dict[str, Any] = {}
    for name in GOLDEN_NAMES:
        path = golden_dir / f"{name}.json"
        try:
            with path.open("r", encoding="utf-8") as handle:
                golden[name] = json.load(handle)
        except (OSError, ValueError) as err:
            raise ConformanceFailure("golden-files", path.name, f"cannot read golden file ({err})") from err
    meta = golden["meta"]
    try:
        counts = meta["counts"]
        for key, name in (("cases", "cases"), ("games", "games"), ("encoderPositions", "encoder")):
            _expect(
                isinstance(golden[name], list) and len(golden[name]) == counts[key],
                "golden-files",
                f"{name}.json",
                f"meta.json lists {counts[key]} entries, the file has "
                f"{len(golden[name]) if isinstance(golden[name], list) else 'no list'}",
            )
    except (KeyError, TypeError) as err:
        raise ConformanceFailure("golden-files", "meta.json", f"malformed meta.json ({err!r})") from err
    return golden


def _check_versions(meta: dict[str, Any], engine_src: Path) -> None:
    current = compute_engine_version(engine_src)
    found = meta.get("engineVersion")
    _expect(
        found == current,
        "engine-version",
        "meta.json",
        f"golden vectors were made for Engine {found}, the Engine sources hash to {current}; "
        "run `npm run golden` in tools/training",
    )
    try:
        check_encoding_version(str(meta.get("encodingVersion")))
    except EncodingVersionMismatch as err:
        raise ConformanceFailure("encoding-version", "meta.json", str(err)) from err
    try:
        layout = tuple((int(e["plane"]), str(e["kind"]), int(e["index"])) for e in meta["packedLayout"])
    except (KeyError, TypeError, ValueError) as err:
        raise ConformanceFailure("packed-layout", "meta.json", f"malformed packedLayout ({err!r})") from err
    _expect(layout == PACKED_LAYOUT, "packed-layout", "meta.json", f"golden layout {layout} != pyengine {PACKED_LAYOUT}")


# ------------------------------------------------------------------ replay helpers


def _board_str(row: torch.Tensor) -> str:
    return "".join(str(int(c)) for c in row.tolist())


def _points(row: torch.Tensor) -> list[int]:
    return [int(i) for i in torch.nonzero(row).flatten().tolist()]


def _make_batch(initials, size, komi, lat, device, history=None) -> GameBatch:
    return GameBatch.from_boards(
        torch.tensor([[int(c) for c in i["board"]] for i in initials], dtype=torch.uint8, device=device),
        size=size,
        to_move=torch.tensor([_TEAM[i["toMove"]] for i in initials], dtype=torch.uint8, device=device),
        turn=torch.tensor([i["turnNumber"] for i in initials], dtype=torch.int32, device=device),
        passes=torch.tensor([i["consecutivePasses"] for i in initials], dtype=torch.int32, device=device),
        history=history,
        komi=komi,
        life_activation_turn=lat,
    )


def _step(batch: GameBatch, actions, expected, device, where: Callable[[int], str], check: str):
    """Apply ``actions[g]`` (None skips the game) and compare with ``expected[g]``."""
    b = batch.batch
    kind = torch.zeros(b, dtype=torch.long)
    point = torch.zeros(b, dtype=torch.long)
    active = torch.zeros(b, dtype=torch.bool)
    for g, a in enumerate(actions):
        if a is not None:
            active[g] = True
            kind[g] = _KIND[a["type"]]
            point[g] = a.get("point", 0)
    res = apply_actions(batch, kind.to(device), point.to(device), active=active.to(device))
    ok, reason = res.ok.cpu(), res.reason.cpu()
    for g, want in enumerate(expected):
        tag = where(g)
        reason_name = REASON_NAMES[int(reason[g])]
        if actions[g] is None:
            _expect(int(reason[g]) == INACTIVE, check, tag, f"inactive game reported {reason_name}")
            continue
        _expect(bool(ok[g]) == want["ok"], check, tag, f"ok: expected {want['ok']}, got {bool(ok[g])} ({reason_name})")
        if not want["ok"]:
            _expect(reason_name == want["reason"], check, tag, f"reason: expected {want['reason']}, got {reason_name}")
            continue
        _expect(_board_str(batch.board[g]) == want["board"], check, tag, "board differs")
        _expect(int(batch.to_move[g]) == _TEAM[want["toMove"]], check, tag, "toMove differs")
        _expect(int(batch.turn[g]) == want["turnNumber"], check, tag, "turnNumber differs")
        _expect(int(batch.passes[g]) == want["consecutivePasses"], check, tag, "consecutivePasses differs")
        ended = want["status"] == "ended"
        _expect((int(batch.status[g]) == 1) == ended, check, tag, "status differs")
        if ended:
            _expect(int(batch.winner[g]) == _WINNER[want["result"]["winner"]], check, tag, "winner differs")
        else:
            _expect(int(batch.winner[g]) == WINNER_NONE, check, tag, "running game has a winner")
        trace = want.get("trace")
        if trace is not None:
            for field, got, key in (
                ("removedByGo", res.removed_by_go, "removedByGo"),
                ("died", res.died, "died"),
                ("born", res.born, "born"),
                ("removedByGoAfterLife", res.removed_after_life, "removedByGoAfterLife"),
            ):
                _expect(_points(got[g].cpu()) == sorted(trace[key]), check, tag, f"trace.{field} differs")


# ------------------------------------------------------------------ checks


def _check_cases(cases, device: torch.device) -> int:
    check = "targeted-cases"
    groups = defaultdict(list)
    for case in cases:
        c = case["config"]
        groups[(c["size"], c["komi"], c["lifeActivationTurn"])].append(case)
    for (size, komi, lat), group in groups.items():
        batch = _make_batch(group, size, komi, lat, device, history=[c["positionKeys"] for c in group])
        for i in range(max(len(c["steps"]) for c in group)):
            mask = legal_mask_full(batch).cpu()
            for g, c in enumerate(group):
                if i < len(c["steps"]):
                    _expect(
                        _points(mask[g]) == c["steps"][i]["legalMoves"],
                        check,
                        f"case '{c['name']}' step {i}",
                        "legal move mask differs",
                    )
            acts = [c["steps"][i]["action"] if i < len(c["steps"]) else None for c in group]
            want = [c["steps"][i]["result"] if i < len(c["steps"]) else None for c in group]
            _step(batch, acts, want, device, lambda g, i=i, grp=group: f"case '{grp[g]['name']}' step {i}", check)
    return len(cases)


def select_gate_games(games: list[dict[str, Any]], count: int = GATE_GAMES) -> list[dict[str, Any]]:
    """``count`` games spread evenly over the board sizes, in file order within each size."""
    by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for game in games:
        by_size[game["config"]["size"]].append(game)
    sizes = sorted(by_size)
    out: list[dict[str, Any]] = []
    for k, size in enumerate(sizes):
        share = count // len(sizes) + (1 if k < count % len(sizes) else 0)
        out.extend(by_size[size][:share])
    return out


def _check_games(games, device: torch.device) -> int:
    check = "golden-games"
    total = 0
    for size in sorted({g["config"]["size"] for g in games}):
        group = [g for g in games if g["config"]["size"] == size]
        komi, lat = group[0]["config"]["komi"], group[0]["config"]["lifeActivationTurn"]
        batch = _make_batch([g["initial"] for g in group], size, komi, lat, device)
        depth = max(len(g["plies"]) for g in group)
        for i in range(depth):
            where = lambda g, i=i, grp=group: f"game '{grp[g]['name']}' (seed {grp[g].get('seed')}) ply {i}"
            n_rej = max(len(g["plies"][i]["rejected"]) if i < len(g["plies"]) else 0 for g in group)
            for j in range(n_rej):
                acts = [
                    g["plies"][i]["rejected"][j]["action"]
                    if i < len(g["plies"]) and j < len(g["plies"][i]["rejected"])
                    else None
                    for g in group
                ]
                want = [
                    {"ok": False, "reason": g["plies"][i]["rejected"][j]["reason"]} if acts[k] is not None else None
                    for k, g in enumerate(group)
                ]
                _step(batch, acts, want, device, lambda g, w=where, j=j: f"{w(g)} rejected proposal {j}", check)
            acts = [g["plies"][i]["action"] if i < len(g["plies"]) else None for g in group]
            want = []
            for g in group:
                if i >= len(g["plies"]):
                    want.append(None)
                    continue
                ply = g["plies"][i]
                w = {"ok": True, **{k: ply[k] for k in ("board", "toMove", "turnNumber", "consecutivePasses", "status")}}
                if ply["status"] == "ended":
                    w["result"] = g["result"]
                want.append(w)
            _step(batch, acts, want, device, where, check)
        # Legal masks at the final position and the final area score.
        mask = legal_mask_full(batch).cpu()
        final_boards = torch.tensor(
            [[int(c) for c in (g["plies"][-1] if g["plies"] else g["initial"])["board"]] for g in group],
            dtype=torch.uint8,
            device=device,
        )
        score = area_score(final_boards, get_tables(size, device), komi)
        for g, game in enumerate(group):
            tag = f"game '{game['name']}' (seed {game.get('seed')}) final position"
            last = game["plies"][-1] if game["plies"] else game["initial"]
            _expect(_points(mask[g]) == last["legalMoves"], check, tag, "legal move mask differs")
            fs = game["finalScore"]
            got = (
                int(score.black_stones[g]), int(score.white_stones[g]),
                int(score.black_area[g]), int(score.white_area[g]),
                float(score.black_total[g]), float(score.white_total[g]), int(score.winner[g]),
            )  # fmt: skip
            want_score = (
                fs["black"]["stones"], fs["white"]["stones"], fs["black"]["area"], fs["white"]["area"],
                fs["black"]["total"], fs["white"]["total"], _WINNER[fs["winner"]],
            )  # fmt: skip
            _expect(got == want_score, check, tag, f"final score {got} != golden {want_score}")
        total += len(group)
    return total


def _check_encoder(vectors, device: torch.device) -> int:
    check = "encoder-vectors"
    for i, v in enumerate(vectors):
        tag = f"encoder vector {i} (size {v['size']}, turn {v['turnNumber']})"
        batch = GameBatch.from_boards(
            torch.tensor([[int(c) for c in v["board"]]], dtype=torch.uint8, device=device),
            size=v["size"],
            to_move=torch.tensor([BLACK if v["toMove"] == "black" else WHITE], dtype=torch.uint8, device=device),
            turn=torch.tensor([v["turnNumber"]], dtype=torch.int32, device=device),
            passes=torch.tensor([v["consecutivePasses"]], dtype=torch.int32, device=device),
            life_activation_turn=v["lifeActivationTurn"],
        )
        bits, scalars = encode_packed(batch)
        _expect(tuple(bits.shape) == (1, 4, bytes_per_bit_plane(v["size"])), check, tag, "packed bit plane shape differs")
        _expect(bits.cpu().numpy().tobytes() == bytes.fromhex(v["packed"]["bits"]), check, tag, "packed bit planes differ")
        want_scalars = torch.tensor(v["packed"]["scalars"], dtype=torch.float32).numpy().tobytes()
        _expect(scalars.cpu().numpy()[0].tobytes() == want_scalars, check, tag, "packed scalars differ")
        want_expanded = bytes.fromhex(v["expanded"])
        got_expanded = encode_expanded(batch).cpu().numpy()[0].reshape(-1).astype("<f4").tobytes()
        _expect(got_expanded == want_expanded, check, tag, "expanded tensor differs")
    return len(vectors)


def _check_openings(openings, meta: dict[str, Any], device: torch.device) -> int:
    check = "opening-vectors"
    _expect(
        openings.get("engineVersion") == meta["engineVersion"],
        check,
        "openings.json",
        f"openings.json was made for Engine {openings.get('engineVersion')}, meta.json says {meta['engineVersion']}",
    )
    lat = openings["lifeActivationTurn"]
    komi = meta["defaultConfig"]["komi"]
    vectors = openings["vectors"]
    for size in sorted({v["size"] for v in vectors}):
        group = [v for v in vectors if v["size"] == size]
        first = vectors.index(group[0])

        def tag(g: int, grp=group, first=first) -> str:
            return f"opening vector #{first + g} ({grp[g]['kind']}, size {grp[g]['size']}, ply {grp[g]['ply']})"

        def reject(row: int, ply: int, reason: str, tag=tag) -> None:
            raise ConformanceFailure(check, tag(row), f"the Python engine rejected the action at ply {ply} ({reason})")

        batches = replay_positions(
            [v["moves"] for v in group], size=size, komi=komi, life_activation_turn=lat, device=device, on_reject=reject
        )
        at = 0
        for batch in batches:
            mask = legal_mask_full(batch).cpu()
            zob = batch.zobrist
            for j in range(batch.batch):
                v, where = group[at + j], tag(at + j)
                _expect(_board_str(batch.board[j]) == v["board"], check, where, "board differs")
                _expect(int(batch.to_move[j]) == _TEAM[v["toMove"]], check, where, "toMove differs")
                _expect(int(batch.turn[j]) == v["turnNumber"], check, where, "turnNumber differs")
                _expect(int(batch.passes[j]) == v["consecutivePasses"], check, where, "consecutivePasses differs")
                _expect((int(batch.status[j]) == 1) == (v["status"] == "ended"), check, where, "status differs")
                n = int(batch.n_hist[j])
                _expect(n == len(v["keys"]), check, where, f"hash history has {n} rows, expected {len(v['keys'])}")
                want = torch.stack([position_key_hash(k, zob) for k in v["keys"]]).cpu()
                _expect(bool((batch.hash_table[j, :n].cpu() == want).all()), check, where, "superko hash history differs")
                _expect(_points(mask[j]) == v["legalMoves"], check, where, "legal move mask differs")
            at += batch.batch
    return len(vectors)


# ------------------------------------------------------------------ entry point


def check_golden(
    device: torch.device | str = "cpu",
    golden_dir: Path | str = DEFAULT_GOLDEN_DIR,
    engine_src: Path | str = DEFAULT_ENGINE_SRC,
    games: int = GATE_GAMES,
) -> dict[str, Any]:
    """Run every check and return a report; raises ``ConformanceFailure`` on the first failure."""
    device = torch.device(device)
    started = time.perf_counter()
    golden = _load_golden(Path(golden_dir))
    _check_versions(golden["meta"], Path(engine_src))
    chosen = select_gate_games(golden["games"], games)
    _expect(len(chosen) == games, "golden-games", "games.json", f"needs {games} golden games, found {len(chosen)}")
    report = {
        "device": str(device),
        "engineVersion": golden["meta"]["engineVersion"],
        "encodingVersion": ENC_V1_VERSION,
        "cases": _check_cases(golden["cases"], device),
        "games": _check_games(chosen, device),
        "encoderVectors": _check_encoder(golden["encoder"], device),
        "openingVectors": _check_openings(golden["openings"], golden["meta"], device),
    }
    report["seconds"] = round(time.perf_counter() - started, 2)
    return report


def run_golden_check(
    device: torch.device | str = "cpu",
    golden_dir: Path | str = DEFAULT_GOLDEN_DIR,
    engine_src: Path | str = DEFAULT_ENGINE_SRC,
    games: int = GATE_GAMES,
) -> dict[str, Any]:
    """Startup gate: returns the report on success, otherwise prints the failure and exits 1."""
    try:
        return check_golden(device, golden_dir, engine_src, games)
    except ConformanceFailure as err:
        print(f"CONFORMANCE FAILED: {err}", file=sys.stderr)
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the pyengine startup conformance gate.")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--games", type=int, default=GATE_GAMES)
    args = parser.parse_args(argv)
    report = run_golden_check(args.device, games=args.games)
    print(f"conformance OK: {json.dumps(report)}")


if __name__ == "__main__":
    main()
