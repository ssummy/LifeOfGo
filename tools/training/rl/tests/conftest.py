"""Shared pytest fixtures: golden vector loader and CPU / CUDA device parametrization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from hypothesis import settings

GOLDEN_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "golden"
GOLDEN_FILES = ("meta", "cases", "games", "encoder", "artifact", "openings", "afterstate")

# Properties 27 to 30 use at least 100 examples; derandomize so failures reproduce.
settings.register_profile("go-life", max_examples=100, derandomize=True, deadline=None)
settings.load_profile("go-life")


def load_golden(name: str) -> Any:
    """Load one committed golden file (`meta`, `cases`, `games`, `encoder`, `artifact`)."""
    if name not in GOLDEN_FILES:
        raise KeyError(f"unknown golden file {name!r}; expected one of {GOLDEN_FILES}")
    path = GOLDEN_DIR / f"{name}.json"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


@pytest.fixture(scope="session")
def golden_dir() -> Path:
    return GOLDEN_DIR


@pytest.fixture(scope="session")
def golden():
    """Callable loader with a per-session cache: `golden("meta")`."""
    cache: dict[str, Any] = {}

    def get(name: str) -> Any:
        if name not in cache:
            cache[name] = load_golden(name)
        return cache[name]

    return get


@pytest.fixture(scope="session")
def default_config(golden) -> dict[str, Any]:
    """Game configuration from the golden meta.json (copy of the Engine DEFAULT_CONFIG)."""
    return dict(golden("meta")["defaultConfig"])


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    """Runs a test on the CPU, and on CUDA when available (otherwise that case is skipped)."""
    name = request.param
    if name == "cuda" and not cuda_available():
        pytest.skip("CUDA device not available")
    torch = pytest.importorskip("torch")
    return torch.device(name)
