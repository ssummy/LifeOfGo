"""Replay ring (Requirements 6.16, 6.25).

The record layout is never hard-coded: ``dtype_from_header`` builds a numpy structured dtype from the
JSON header of a sample file (``packages/learned/src/samples.ts``), so the Python batched backend and the
node-reference backend feed one ring with one record format.

The ring keeps the most recent ``capacity`` records. Sampling and serialization use chronological order
(oldest first), so a ring restored from ``to_bytes`` samples exactly like the original.
"""
from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np

SAMPLE_MAGIC = b"GLSAMP1\x00"
SAMPLE_FORMAT_VERSION = 1
_NP_TYPES = {"uint8": "u1", "int8": "i1", "int16": "<i2", "float32": "<f4"}


class SampleFormatError(ValueError):
    """A sample file or header that does not match the expected format."""


def dtype_from_header(header: dict[str, Any]) -> np.dtype:
    """Build the record dtype from a sample-file header (field list with byte offsets)."""
    try:
        names, formats, offsets = [], [], []
        for f in header["fields"]:
            base = _NP_TYPES[f["type"]]
            count = int(f["count"])
            names.append(f["name"])
            formats.append(base if count == 1 else (base, (count,)))
            offsets.append(int(f["offset"]))
        itemsize = int(header["recordSize"])
        dt = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": itemsize})
    except (KeyError, TypeError, ValueError) as exc:
        raise SampleFormatError(f"bad sample header fields: {exc!r}") from exc
    return dt


def parse_sample_file(data: bytes) -> tuple[dict[str, Any], np.ndarray]:
    """Parse a sample file into ``(header, records)``. Raises ``SampleFormatError`` when malformed."""
    m = len(SAMPLE_MAGIC)
    if len(data) < m + 4:
        raise SampleFormatError("file too short")
    if data[:m] != SAMPLE_MAGIC:
        raise SampleFormatError("bad magic")
    (header_len,) = struct.unpack_from("<I", data, m)
    start = m + 4 + header_len
    if start > len(data):
        raise SampleFormatError("header exceeds file")
    try:
        header = json.loads(data[m + 4 : start].decode("ascii"))
    except ValueError as exc:
        raise SampleFormatError("header is not valid JSON") from exc
    if header.get("formatVersion") != SAMPLE_FORMAT_VERSION:
        raise SampleFormatError(f"unsupported formatVersion {header.get('formatVersion')!r}")
    dtype = dtype_from_header(header)
    count = header.get("recordCount")
    if not isinstance(count, int) or count < 0 or len(data) != start + count * dtype.itemsize:
        raise SampleFormatError("record data length does not match recordCount")
    records = np.frombuffer(data, dtype=dtype, count=count, offset=start).copy()
    return header, records


class ReplayRing:
    """Fixed-capacity ring of structured records that keeps the newest ``capacity`` ones."""

    def __init__(self, capacity: int, dtype: np.dtype) -> None:
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError(f"capacity must be a positive integer, got {capacity!r}")
        self.capacity = capacity
        self.dtype = np.dtype(dtype)
        self._buf = np.zeros(capacity, dtype=self.dtype)
        self._start = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def append(self, records: np.ndarray) -> None:
        """Append records (oldest first). Only the newest ``capacity`` of a long input are kept."""
        records = np.asarray(records)
        if records.dtype != self.dtype:
            raise SampleFormatError("record dtype does not match the replay ring")
        if records.ndim != 1:
            raise ValueError("records must be one-dimensional")
        if len(records) > self.capacity:
            records = records[-self.capacity :]
        n = len(records)
        if n == 0:
            return
        write = (self._start + self._size) % self.capacity
        first = min(n, self.capacity - write)
        self._buf[write : write + first] = records[:first]
        if first < n:
            self._buf[: n - first] = records[first:]
        overflow = max(0, self._size + n - self.capacity)
        self._start = (self._start + overflow) % self.capacity
        self._size = min(self.capacity, self._size + n)

    def append_sample_file(self, data: bytes, expected_dtype: np.dtype | None = None) -> int:
        """Parse a node-reference sample file and append its records. Returns the record count."""
        _, records = parse_sample_file(data)
        if records.dtype != (expected_dtype if expected_dtype is not None else self.dtype):
            raise SampleFormatError("sample file record layout differs from the replay ring")
        self.append(records)
        return len(records)

    def chronological(self) -> np.ndarray:
        """All records, oldest first (a copy)."""
        idx = (self._start + np.arange(self._size)) % self.capacity
        return self._buf[idx]

    def sample(self, rng: np.random.Generator, batch_size: int) -> np.ndarray:
        """Draw ``batch_size`` records uniformly with replacement using ``rng``."""
        if self._size == 0:
            raise ValueError("cannot sample from an empty replay ring")
        picks = rng.integers(0, self._size, size=batch_size)
        return self._buf[(self._start + picks) % self.capacity]

    def to_bytes(self) -> bytes:
        return self.chronological().tobytes()

    @classmethod
    def from_bytes(cls, data: bytes, capacity: int, dtype: np.dtype) -> "ReplayRing":
        dtype = np.dtype(dtype)
        if len(data) % dtype.itemsize != 0:
            raise SampleFormatError("replay data length is not a multiple of the record size")
        ring = cls(capacity, dtype)
        ring.append(np.frombuffer(data, dtype=dtype).copy())
        return ring

    def dtype_description(self) -> dict[str, Any]:
        """JSON-serializable field list, stored in checkpoint metadata."""
        back = {np.dtype(v): k for k, v in _NP_TYPES.items()}
        fields = []
        for n in self.dtype.names or ():
            sub, offset = self.dtype.fields[n][0], self.dtype.fields[n][1]
            base = sub.base
            count = int(np.prod(sub.shape)) if sub.shape else 1
            fields.append({"name": n, "type": back[np.dtype(base)], "count": count, "offset": offset})
        return {"recordSize": self.dtype.itemsize, "fields": fields}
