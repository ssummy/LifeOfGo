"""Opening_Loader (Requirement 22.10 to 22.14, design section 9).

``load_library`` reads and verifies an Opening_Library written by ``tools/training/src/openings``,
selects the positions inside ``openings.plyRange``, replays every move list through ``pyengine`` in
chunks of ``REPLAY_CHUNK`` games and returns the host-side ``OpeningStates`` cache, including the
superko hash history. Every failure raises ``OpeningLibraryError`` (a ``ConfigError`` for an empty
ply selection); ``load_library_or_exit`` turns it into a non-zero exit that names the file.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from config import ConfigError
from pyengine.board import BLACK, WHITE, GameBatch
from pyengine.rules import PASS, PLACE, REASON_NAMES, STATUS_PLAYING, apply_actions

OPENING_FORMAT = "glopen-v1"
REPLAY_CHUNK = 256
REGENERATE_COMMAND = "npm run openings -w tools/training"
_SIDE = {"black": int(BLACK), "white": int(WHITE)}


class OpeningLibraryError(Exception):
    """A library that cannot be used. The message names the file and the problem."""

    def __init__(self, path: Path | str, problem: str) -> None:
        self.path = str(path)
        self.problem = problem
        super().__init__(f"opening library '{path}': {problem}")


@dataclass
class OpeningStates:
    """Host (CPU) cache of the replayed Opening_Positions, ``K`` rows of one board size."""

    size: int
    board: torch.Tensor  # [K, N] uint8
    to_move: torch.Tensor  # [K] uint8
    turn: torch.Tensor  # [K] int32, 1-based (equals ply + 1)
    passes: torch.Tensor  # [K] int32
    status: torch.Tensor  # [K] uint8
    n_hist: torch.Tensor  # [K] int32, equals ply + 1
    hash_table: torch.Tensor  # [K, max_ply + 1, 2] int64
    ply: torch.Tensor  # [K] int32
    source_index: torch.Tensor  # [K] int64, index of the position in the library file
    komi: float
    life_activation_turn: int
    body_sha256: str

    @property
    def count(self) -> int:
        return int(self.board.shape[0])


def canonical_body_sha256(positions: Sequence[dict[str, Any]]) -> str:
    """SHA-256 of the canonical JSON (compact, sorted keys, UTF-8) of ``positions``."""
    text = json.dumps(positions, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _parse(path: Path) -> dict[str, Any]:
    """Read the file and verify format, field types, counts and ``bodySha256``."""
    fail = lambda problem: OpeningLibraryError(path, problem)  # noqa: E731
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as err:
        raise fail(f"cannot read the file ({err.strerror or err})") from err
    except UnicodeDecodeError as err:
        raise fail(f"malformed, not UTF-8 text ({err})") from err
    try:
        lib = json.loads(text)
    except ValueError as err:
        raise fail(f"malformed, not valid JSON ({err})") from err
    if not isinstance(lib, dict) or not isinstance(lib.get("header"), dict) or not isinstance(lib.get("positions"), list):
        raise fail("malformed, expected an object with 'header' and 'positions'")
    h, positions = lib["header"], lib["positions"]
    if h.get("format") != OPENING_FORMAT:
        raise fail(
            f"library format version {h.get('format')!r} differs from {OPENING_FORMAT!r}; "
            f"regenerate it with `{REGENERATE_COMMAND}`"
        )
    for key in ("boardSize", "perSide"):
        if not _is_int(h.get(key)):
            raise fail(f"malformed, header.{key} must be an integer")
    for key in ("engineVersion", "bodySha256"):
        if not isinstance(h.get(key), str):
            raise fail(f"malformed, header.{key} must be a string")
    gc = h.get("gameConfig")
    if not isinstance(gc, dict) or not _is_int(gc.get("lifeActivationTurn")) or not isinstance(gc.get("komi"), (int, float)):
        raise fail("malformed, header.gameConfig needs komi and lifeActivationTurn")
    c = h.get("counts")
    if not isinstance(c, dict) or not all(_is_int(c.get(k)) for k in ("black", "white", "total")):
        raise fail("malformed, header.counts must hold integers black, white and total")
    n_points = h["boardSize"] * h["boardSize"]
    black = white = 0
    for i, p in enumerate(positions):
        if (
            not isinstance(p, dict)
            or p.get("toMove") not in _SIDE
            or not isinstance(p.get("moves"), list)
            or not _is_int(p.get("ply"))
        ):
            raise fail(f"malformed, positions[{i}] needs toMove, ply and moves")
        if not all(_is_int(m) and -1 <= m < n_points for m in p["moves"]):
            raise fail(f"malformed, positions[{i}].moves holds an invalid action")
        if p["ply"] != len(p["moves"]):
            raise fail(f"positions[{i}].ply ({p['ply']}) does not equal moves.length ({len(p['moves'])})")
        if p["toMove"] == "black":
            black += 1
        else:
            white += 1
    if (c["black"], c["white"], c["total"]) != (black, white, len(positions)):
        raise fail(
            f"header.counts {c['black']}/{c['white']}/{c['total']} disagree with the positions "
            f"{black}/{white}/{len(positions)}"
        )
    if canonical_body_sha256(positions) != h["bodySha256"]:
        raise fail("bodySha256 does not match the positions (the file was changed or is truncated)")
    return lib


def _check_engine_version(path: Path, header: dict[str, Any], golden_meta: dict[str, Any]) -> None:
    want = golden_meta.get("engineVersion")
    if header["engineVersion"] != want:
        raise OpeningLibraryError(
            path,
            f"engineVersion {header['engineVersion']} differs from the golden engineVersion {want}; "
            f"regenerate the library with `{REGENERATE_COMMAND}`",
        )


def replay_positions(
    moves: Sequence[Sequence[int]],
    *,
    size: int,
    komi: float,
    life_activation_turn: int,
    device: torch.device | str = "cpu",
    chunk: int = REPLAY_CHUNK,
    on_reject=None,
) -> list[GameBatch]:
    """Replay move lists from the empty board, ``chunk`` games at a time (one batch per chunk).

    At step ``t`` every game with ``t < len(moves)`` receives its action and the others are masked
    inactive. ``on_reject(row, ply, reason_name)`` is called for the first rejected action and must
    raise; without it a ``RuntimeError`` is raised. Every returned batch holds ``max_ply + 1`` hash rows.
    """
    dev = torch.device(device)
    out: list[GameBatch] = []
    for start in range(0, len(moves), chunk):
        part = moves[start : start + chunk]
        b = len(part)
        depth = max((len(m) for m in part), default=0)
        batch = GameBatch.new(
            b, size, device=dev, komi=komi, life_activation_turn=life_activation_turn, max_turns=max(depth, 1)
        )
        lens = torch.tensor([len(m) for m in part], dtype=torch.long)
        act = torch.full((b, max(depth, 1)), -1, dtype=torch.long)
        for g, m in enumerate(part):
            if m:
                act[g, : len(m)] = torch.tensor(m, dtype=torch.long)
        for t in range(depth):
            active = lens > t
            a = act[:, t]
            kind = torch.where(a < 0, torch.full_like(a, PASS), torch.full_like(a, PLACE))
            res = apply_actions(batch, kind.to(dev), a.clamp(min=0).to(dev), active=active.to(dev))
            bad = active & ~res.ok.cpu()
            if bool(bad.any()):
                g = int(torch.nonzero(bad)[0])
                name = REASON_NAMES[int(res.reason[g])]
                if on_reject is not None:
                    on_reject(start + g, t, name)
                raise RuntimeError(f"action {int(a[g])} at ply {t} of game {start + g} rejected: {name}")
        out.append(batch)
    return out


def load_library(
    path: Path | str,
    golden_meta: dict[str, Any],
    cfg: dict[str, Any],
    device: torch.device | str = "cpu",
) -> OpeningStates:
    """Load, verify and replay the library. ``cfg`` is the full config or its ``openings`` section."""
    path = Path(path)
    op = cfg["openings"] if "openings" in cfg else cfg
    lib = _parse(path)
    header = lib["header"]
    _check_engine_version(path, header, golden_meta)
    lo, hi = op["plyRange"]
    chosen = [(i, p) for i, p in enumerate(lib["positions"]) if lo <= p["ply"] <= hi]
    if not chosen:
        raise ConfigError("openings.plyRange", f"[{lo}, {hi}] selects none of the {len(lib['positions'])} positions in {path}")

    def reject(row: int, ply: int, reason: str) -> None:
        raise OpeningLibraryError(path, f"the Python engine rejected the action at ply {ply} of position {chosen[row][0]} ({reason})")

    size = header["boardSize"]
    komi, lat = float(header["gameConfig"]["komi"]), header["gameConfig"]["lifeActivationTurn"]
    batches = replay_positions(
        [p["moves"] for _, p in chosen], size=size, komi=komi, life_activation_turn=lat, device=device, on_reject=reject
    )
    max_ply = max(p["ply"] for _, p in chosen)
    rows = max_ply + 1

    def cat(name: str) -> torch.Tensor:
        return torch.cat([getattr(b, name).cpu() for b in batches], dim=0)

    table = torch.zeros((len(chosen), rows, 2), dtype=torch.int64)
    at = 0
    for b in batches:
        table[at : at + b.batch, : b.hash_table.shape[1]] = b.hash_table.cpu()[:, :rows]
        at += b.batch
    states = OpeningStates(
        size=size,
        board=cat("board"),
        to_move=cat("to_move"),
        turn=cat("turn"),
        passes=cat("passes"),
        status=cat("status"),
        n_hist=cat("n_hist"),
        hash_table=table,
        ply=torch.tensor([p["ply"] for _, p in chosen], dtype=torch.int32),
        source_index=torch.tensor([i for i, _ in chosen], dtype=torch.long),
        komi=komi,
        life_activation_turn=lat,
        body_sha256=header["bodySha256"],
    )
    _verify_states(path, states, [p["toMove"] for _, p in chosen])
    return states


def _verify_states(path: Path, s: OpeningStates, sides: Sequence[str]) -> None:
    """Post-replay checks: turn, status, side to move and history length of every position."""
    for k in range(s.count):
        src, ply = int(s.source_index[k]), int(s.ply[k])
        problem = None
        if int(s.turn[k]) != ply + 1:
            problem = f"turn {int(s.turn[k])} after the replay, expected {ply + 1}"
        elif int(s.status[k]) != STATUS_PLAYING:
            problem = "the game is over after the replay"
        elif int(s.to_move[k]) != _SIDE[sides[k]]:
            problem = f"{sides[k]} is recorded to move but the replay ends with the other side to move"
        elif int(s.n_hist[k]) != ply + 1:
            problem = f"hash history has {int(s.n_hist[k])} rows, expected {ply + 1}"
        if problem:
            raise OpeningLibraryError(path, f"position {src}: {problem}")


def load_library_or_exit(
    path: Path | str, golden_meta: dict[str, Any], cfg: dict[str, Any], device: torch.device | str = "cpu"
) -> OpeningStates:
    """``load_library`` that prints the problem and exits with status 1 on any failure."""
    try:
        return load_library(path, golden_meta, cfg, device)
    except (OpeningLibraryError, ConfigError) as err:
        print(f"OPENING LIBRARY FAILED: {err}", file=sys.stderr)
        sys.exit(1)
