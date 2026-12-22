"""Training checkpoints: atomic write, verification, resume (Requirements 6.17, 6.26, 16.8, 16.9).

Layout of ``<root>/ckpt-000012/``: ``state.pt``, ``replay.bin``, ``meta.json`` (format ``rl-ckpt-v1``
with SHA-256 values of the other files) and a ``DONE`` marker written last. A checkpoint is built in
``ckpt-000012.tmp/``, renamed, and then ``LATEST`` is replaced atomically with ``os.replace``. Only the
last two complete checkpoints are kept. Readers never modify any file.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from data import ReplayRing, dtype_from_header

CHECKPOINT_FORMAT = "rl-ckpt-v1"
CODE_VERSION = 1
KEEP_CHECKPOINTS = 2
STATE_FILE = "state.pt"
REPLAY_FILE = "replay.bin"
META_FILE = "meta.json"
DONE_FILE = "DONE"
LATEST_FILE = "LATEST"
_NAME_RE = re.compile(r"^ckpt-(\d{6})$")


class CheckpointError(RuntimeError):
    """A missing, incomplete or corrupt checkpoint. The message names the problem."""


def checkpoint_name(index: int) -> str:
    return f"ckpt-{index:06d}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_write(path: Path, data: bytes) -> None:
    with path.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def list_complete(root: str | Path) -> list[Path]:
    """Complete checkpoint directories (name matches and ``DONE`` exists), oldest first."""
    root = Path(root)
    if not root.is_dir():
        return []
    found = [
        p for p in root.iterdir() if p.is_dir() and _NAME_RE.match(p.name) and (p / DONE_FILE).is_file()
    ]
    return sorted(found, key=lambda p: p.name)


def write_checkpoint(
    root: str | Path,
    index: int,
    state: dict[str, Any],
    replay: ReplayRing,
    meta: dict[str, Any],
) -> Path:
    """Write checkpoint ``index`` atomically, update ``LATEST`` and prune old ones.

    ``state`` is saved with ``torch.save`` (model, optimizer and generator states). ``meta`` holds the
    JSON-serializable fields (iteration, phase, trainStep, elapsedSeconds, config, seed and so on);
    ``format``, ``codeVersion``, ``replay`` and ``files`` are added here.
    """
    import torch

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    name = checkpoint_name(index)
    final = root / name
    tmp = root / f"{name}.tmp"
    if final.exists():
        raise CheckpointError(f"checkpoint {name} already exists")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        torch.save(state, tmp / STATE_FILE)
        _fsync_write(tmp / REPLAY_FILE, replay.to_bytes())
        full = dict(meta)
        full.update(
            {
                "format": CHECKPOINT_FORMAT,
                "codeVersion": CODE_VERSION,
                "replay": {
                    "capacity": replay.capacity,
                    "count": len(replay),
                    **replay.dtype_description(),
                },
                "files": {STATE_FILE: _sha256(tmp / STATE_FILE), REPLAY_FILE: _sha256(tmp / REPLAY_FILE)},
            }
        )
        _fsync_write(tmp / META_FILE, json.dumps(full, indent=2, sort_keys=True).encode("utf-8"))
        _fsync_write(tmp / DONE_FILE, b"done\n")
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    latest_tmp = root / f"{LATEST_FILE}.tmp"
    _fsync_write(latest_tmp, (name + "\n").encode("utf-8"))
    os.replace(latest_tmp, root / LATEST_FILE)
    _cleanup(root)
    return final


def _cleanup(root: Path) -> None:
    """Delete stale ``.tmp`` directories and all but the last two complete checkpoints."""
    for p in root.iterdir():
        if p.is_dir() and p.name.endswith(".tmp"):
            shutil.rmtree(p, ignore_errors=True)
    for p in list_complete(root)[:-KEEP_CHECKPOINTS]:
        shutil.rmtree(p, ignore_errors=True)


def verify_checkpoint(path: str | Path) -> dict[str, Any]:
    """Check one checkpoint directory and return its metadata. Raises ``CheckpointError``."""
    path = Path(path)
    if not path.is_dir():
        raise CheckpointError(f"checkpoint directory {path} does not exist")
    if not (path / DONE_FILE).is_file():
        raise CheckpointError(f"checkpoint {path.name} is incomplete: missing {DONE_FILE}")
    try:
        meta = json.loads((path / META_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"checkpoint {path.name}: {META_FILE} is missing or unparsable ({exc})") from exc
    if not isinstance(meta, dict) or meta.get("format") != CHECKPOINT_FORMAT:
        got = meta.get("format") if isinstance(meta, dict) else meta
        raise CheckpointError(f"checkpoint {path.name}: unsupported format {got!r}, expected {CHECKPOINT_FORMAT!r}")
    files = meta.get("files")
    if not isinstance(files, dict) or set(files) != {STATE_FILE, REPLAY_FILE}:
        raise CheckpointError(f"checkpoint {path.name}: {META_FILE} has a bad files table")
    for fname, digest in files.items():
        f = path / fname
        if not f.is_file():
            raise CheckpointError(f"checkpoint {path.name}: file {fname} is missing")
        if _sha256(f) != digest:
            raise CheckpointError(f"checkpoint {path.name}: SHA-256 mismatch for {fname} (corrupt or truncated)")
    return meta


def latest_checkpoint(root: str | Path) -> Path | None:
    """The directory named by ``LATEST``, or ``None`` when the root has no ``LATEST``."""
    root = Path(root)
    pointer = root / LATEST_FILE
    if not pointer.is_file():
        return None
    name = pointer.read_text(encoding="utf-8").strip()
    if not _NAME_RE.match(name):
        raise CheckpointError(f"{LATEST_FILE} names an invalid checkpoint {name!r}")
    return root / name


def load_checkpoint(path: str | Path) -> tuple[dict[str, Any], dict[str, Any], ReplayRing]:
    """Verify and load one checkpoint: ``(meta, state, replay)``."""
    import torch

    path = Path(path)
    meta = verify_checkpoint(path)
    rep = meta.get("replay")
    try:
        dtype = dtype_from_header(rep)
        ring = ReplayRing.from_bytes((path / REPLAY_FILE).read_bytes(), int(rep["capacity"]), dtype)
        if len(ring) != rep["count"]:
            raise ValueError(f"replay holds {len(ring)} records, meta says {rep['count']}")
        state = torch.load(path / STATE_FILE, map_location="cpu", weights_only=False)
    except Exception as exc:  # unparsable payload despite a matching hash
        raise CheckpointError(f"checkpoint {path.name}: cannot load contents ({exc})") from exc
    return meta, state, ring


def resume(root: str | Path) -> tuple[dict[str, Any], dict[str, Any], ReplayRing] | None:
    """Load the checkpoint named by ``LATEST``. Returns ``None`` for a fresh run (no ``LATEST``).

    A broken ``LATEST`` checkpoint raises ``CheckpointError`` and nothing on disk changes.
    """
    path = latest_checkpoint(root)
    if path is None:
        return None
    return load_checkpoint(path)


def next_index(root: str | Path) -> int:
    """Index for the next checkpoint: one above the highest complete one."""
    done = list_complete(root)
    return int(done[-1].name[5:]) + 1 if done else 0


# ---------------------------------------------------------------- seeded openings (Requirements 22.28 to 22.30)


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes, lowercase hex."""
    return _sha256(Path(path))


def openings_record(
    enabled: bool, library_sha256: str | None, config: dict[str, Any], library_path: str | None = None
) -> dict[str, Any]:
    """The ``openings`` entry of ``meta.json``. ``enabled`` means the run used the library."""
    return {
        "enabled": bool(enabled),
        "librarySha256": library_sha256 if enabled else None,
        "libraryPath": library_path if enabled else None,
        "config": config,
    }


def openings_of(meta: dict[str, Any]) -> dict[str, Any] | None:
    """The recorded entry, or ``None`` for a checkpoint written before openings existed."""
    rec = meta.get("openings")
    return rec if isinstance(rec, dict) else None


def _openings_config_without_path(config: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in config.items() if k != "libraryPath"}


def check_openings_resume(
    meta: dict[str, Any], checkpoint_name_: str, current: dict[str, Any], wants_positive_share: bool
) -> None:
    """Refuse a resume that would mix opening regimes. Reads only; raises ``CheckpointError``.

    ``current`` is ``openings_record`` of this run. A checkpoint without the record counts as
    ``enabled: false``, so resuming it with a positive Opening_Share is refused. With a record, the
    ``openings`` configuration (except the library path) and the library SHA-256 must match.
    """
    recorded = openings_of(meta)
    if recorded is None:
        if wants_positive_share:
            raise CheckpointError(
                f"checkpoint {checkpoint_name_} was written before seeded openings existed (no 'openings' record, "
                "treated as openings.enabled false), but this run uses a positive Opening_Share; "
                "resuming would mix self-play data from two regimes. Start a new run in a new checkpoint "
                "directory, or set openings.enabled to false or openings.openingShare to 0"
            )
        return
    if _openings_config_without_path(recorded.get("config") or {}) != _openings_config_without_path(current["config"]):
        raise CheckpointError(
            f"checkpoint {checkpoint_name_}: the 'openings' configuration differs from the one the checkpoint was "
            f"written with (checkpoint {recorded.get('config')!r}, now {current['config']!r})"
        )
    if recorded.get("enabled") and current["enabled"] and recorded.get("librarySha256") != current["librarySha256"]:
        raise CheckpointError(
            f"opening library mismatch: checkpoint {checkpoint_name_} was written with '{recorded.get('libraryPath')}' "
            f"(SHA-256 {recorded.get('librarySha256')}), but this run loads '{current['libraryPath']}' "
            f"(SHA-256 {current['librarySha256']}); the checkpoint files are unchanged"
        )
