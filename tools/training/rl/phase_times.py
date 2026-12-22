"""Phase timers for the per-iteration log (Requirements 6.10, 6.28).

``PhaseTimes`` accumulates wall-clock seconds per named phase. When a CUDA device is in use, the
device is synchronized at every phase boundary so that asynchronous kernels are charged to the phase
that launched them.

Phases used by the trainer: ``inference`` (encode and network forward), ``engine`` (rule stepping,
truncation scoring and refill), ``replay`` (recording samples), ``train``, ``checkpoint``, ``export``.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator

import torch

PHASES = ("inference", "engine", "replay", "train", "checkpoint", "export")

# Log keys (design section 4, "Budget, checkpoints and logging").
LOG_KEYS = {
    "inference": "inferenceSeconds",
    "engine": "engineSeconds",
    "replay": "replaySeconds",
    "train": "trainSeconds",
    "checkpoint": "checkpointSeconds",
    "export": "exportSeconds",
}


class PhaseTimes:
    """Accumulating phase timers. Phases may not be nested."""

    def __init__(self, device: torch.device | str | None = None) -> None:
        self.device = torch.device(device) if device is not None else None
        self.seconds: dict[str, float] = {name: 0.0 for name in PHASES}
        self._open: str | None = None

    def _sync(self) -> None:
        if self.device is not None and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        if name not in self.seconds:
            self.seconds[name] = 0.0
        if self._open is not None:
            raise RuntimeError(f"phase '{name}' started inside phase '{self._open}'")
        self._open = name
        self._sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self.seconds[name] += time.perf_counter() - start
            self._open = None

    def total(self) -> float:
        return sum(self.seconds.values())

    def reset(self) -> None:
        for name in self.seconds:
            self.seconds[name] = 0.0

    def as_dict(self) -> dict[str, float]:
        """Seconds keyed by the log field names (``inferenceSeconds`` and so on)."""
        out = {LOG_KEYS.get(name, f"{name}Seconds"): value for name, value in self.seconds.items()}
        return out

    def inference_fraction(self, denominator: float | None = None) -> float:
        """Share of ``denominator`` (default: the phase total) spent in network inference."""
        d = self.total() if denominator is None else denominator
        return self.seconds["inference"] / d if d > 0 else 0.0
