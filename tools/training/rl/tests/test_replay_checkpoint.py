"""Replay ring and checkpoint tests (Requirements 6.16, 6.17, 6.25, 6.26, 16.8, 16.9)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, strategies as st

from checkpoint import (
    CheckpointError,
    list_complete,
    load_checkpoint,
    next_index,
    resume,
    verify_checkpoint,
    write_checkpoint,
)
from data import ReplayRing, SampleFormatError, dtype_from_header, parse_sample_file

BPP = 3  # tiny board layout: 4 planes * 3 bytes
HEADER_FIELDS = [
    {"name": "bits", "type": "uint8", "count": 4 * BPP, "offset": 0},
    {"name": "scalars", "type": "float32", "count": 4, "offset": 12},
    {"name": "action", "type": "int16", "count": 1, "offset": 28},
    {"name": "reward", "type": "int8", "count": 1, "offset": 30},
    {"name": "temperature", "type": "float32", "count": 1, "offset": 31},
    {"name": "flags", "type": "uint8", "count": 1, "offset": 35},
]
HEADER = {"formatVersion": 1, "recordSize": 36, "fields": HEADER_FIELDS}
DTYPE = dtype_from_header(HEADER)


def make_records(n: int, start: int = 0) -> np.ndarray:
    rec = np.zeros(n, dtype=DTYPE)
    rec["action"] = np.arange(start, start + n) % 30000
    rec["reward"] = 1
    return rec


def sample_file(rec: np.ndarray, header_override: dict | None = None) -> bytes:
    header = dict(HEADER, recordCount=len(rec))
    header.update(header_override or {})
    hb = json.dumps(header).encode("ascii")
    return b"GLSAMP1\x00" + struct.pack("<I", len(hb)) + hb + rec.tobytes()


def test_dtype_matches_ts_layout():
    assert DTYPE.itemsize == 36
    assert DTYPE["scalars"].shape == (4,)
    assert DTYPE.fields["flags"][1] == 35


def test_parse_sample_file_roundtrip_and_errors():
    rec = make_records(5)
    header, parsed = parse_sample_file(sample_file(rec))
    assert header["recordCount"] == 5 and parsed.tobytes() == rec.tobytes()
    with pytest.raises(SampleFormatError):
        parse_sample_file(b"BADMAGIC" + sample_file(rec)[8:])
    with pytest.raises(SampleFormatError):
        parse_sample_file(sample_file(rec)[:-1])


def test_append_sample_file_feeds_ring():
    ring = ReplayRing(10, DTYPE)
    assert ring.append_sample_file(sample_file(make_records(4))) == 4
    assert len(ring) == 4


@given(
    st.integers(1, 12),
    st.lists(st.integers(0, 20), min_size=0, max_size=6),
)
def test_ring_keeps_newest_capacity(capacity, chunks):
    ring = ReplayRing(capacity, DTYPE)
    total = 0
    for n in chunks:
        ring.append(make_records(n, total))
        total += n
    expected = np.arange(max(0, total - capacity), total)
    assert len(ring) == min(capacity, total)
    assert list(ring.chronological()["action"]) == list(expected)


def test_sample_is_deterministic_and_restored_ring_samples_equal():
    ring = ReplayRing(8, DTYPE)
    ring.append(make_records(13))
    restored = ReplayRing.from_bytes(ring.to_bytes(), 8, DTYPE)
    a = ring.sample(np.random.Generator(np.random.PCG64(7)), 6)
    b = restored.sample(np.random.Generator(np.random.PCG64(7)), 6)
    assert a.tobytes() == b.tobytes()


def make_ckpt(root: Path, index: int, n: int = 5) -> Path:
    ring = ReplayRing(8, DTYPE)
    ring.append(make_records(n))
    state = {"w": torch.arange(4, dtype=torch.float32), "rng": np.random.PCG64(3).state}
    return write_checkpoint(root, index, state, ring, {"iteration": index, "seed": 1, "elapsedSeconds": 1.5})


def test_checkpoint_round_trip_and_latest(tmp_path):
    assert resume(tmp_path) is None
    make_ckpt(tmp_path, 0, n=11)
    meta, state, ring = resume(tmp_path)
    assert meta["iteration"] == 0 and meta["format"] == "rl-ckpt-v1"
    assert torch.equal(state["w"], torch.arange(4, dtype=torch.float32))
    assert state["rng"] == np.random.PCG64(3).state
    assert len(ring) == 8 and ring.chronological().tobytes() == make_records(11, 0)[-8:].tobytes()
    assert (tmp_path / "LATEST").read_text().strip() == "ckpt-000000"


def test_keeps_last_two_and_removes_stale_tmp(tmp_path):
    (tmp_path / "ckpt-000099.tmp").mkdir()
    for i in range(4):
        make_ckpt(tmp_path, i)
    assert [p.name for p in list_complete(tmp_path)] == ["ckpt-000002", "ckpt-000003"]
    assert not (tmp_path / "ckpt-000099.tmp").exists()
    assert next_index(tmp_path) == 4
    assert (tmp_path / "LATEST").read_text().strip() == "ckpt-000003"


def test_interrupted_write_leaves_latest_complete(tmp_path):
    make_ckpt(tmp_path, 0)
    (tmp_path / "ckpt-000001.tmp").mkdir()  # simulated crash mid-write
    assert [p.name for p in list_complete(tmp_path)] == ["ckpt-000000"]
    assert resume(tmp_path)[0]["iteration"] == 0


@pytest.mark.parametrize("damage", ["no_done", "bad_hash", "truncated", "bad_format", "bad_json"])
def test_corruption_is_rejected_and_files_unchanged(tmp_path, damage):
    ckpt = make_ckpt(tmp_path, 0)
    if damage == "no_done":
        (ckpt / "DONE").unlink()
    elif damage == "bad_hash":
        data = bytearray((ckpt / "replay.bin").read_bytes())
        data[0] ^= 0xFF
        (ckpt / "replay.bin").write_bytes(bytes(data))
    elif damage == "truncated":
        data = (ckpt / "state.pt").read_bytes()
        (ckpt / "state.pt").write_bytes(data[:-5])
    elif damage == "bad_format":
        meta = json.loads((ckpt / "meta.json").read_text())
        meta["format"] = "rl-ckpt-v0"
        (ckpt / "meta.json").write_text(json.dumps(meta))
    else:
        (ckpt / "meta.json").write_text("{not json")
    before = {p.name: p.read_bytes() for p in ckpt.iterdir()}
    with pytest.raises(CheckpointError):
        verify_checkpoint(ckpt)
    with pytest.raises(CheckpointError):
        resume(tmp_path)
    with pytest.raises(CheckpointError):
        load_checkpoint(ckpt)
    assert {p.name: p.read_bytes() for p in ckpt.iterdir()} == before
