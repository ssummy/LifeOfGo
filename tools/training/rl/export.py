"""Export a trained PolicyValueNet as the shared Model_Artifact (manifest.json + weights.bin).

BatchNorm is folded into the preceding convolution in float64:
    scale = gamma / sqrt(var + eps);  W' = W * scale;  b' = beta - mean * scale
Tensors are written as little-endian Float32 in the `tensorSpecs` order of
`packages/learned/src/artifact/layers.ts`, and the manifest text follows `serializeManifest`
(fixed key order, two-space indentation, trailing newline), so both languages write the same bytes.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from afterstate import AfterstateValueNet
from model import (
    MAX_BLOCKS,
    MAX_CHANNELS,
    MAX_VALUE_HIDDEN,
    STEM_INPUT_PLANES,
    PolicyValueNet,
)

MANIFEST_FORMAT_VERSION = 1
ENCODING_VERSION = "enc-v1"
MANIFEST_FILE = "manifest.json"
WEIGHTS_FILE = "weights.bin"
SIZE_CAP_BYTES = 1024 * 1024
SUPPORTED_SIZES = (9, 13, 19)
VALUE_PERSPECTIVE = "to-move-negated"
RADIUS_RANGE = (1, 4)
MAX_CANDIDATES_RANGE = (1, 128)


class ExportError(ValueError):
    """The model cannot be exported (size cap, architecture limits, non-finite weights, bad fields)."""


def _f64(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float64).numpy()


def _fold(conv_w: torch.Tensor, bn: torch.nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm (eval statistics) into a bias-free conv. Returns `W[ky][kx][cin][cout]`, `b[cout]`."""
    w = _f64(conv_w)  # [cout, cin, ky, kx]
    gamma = _f64(bn.weight)
    beta = _f64(bn.bias)
    mean = _f64(bn.running_mean)
    var = _f64(bn.running_var)
    scale = gamma / np.sqrt(var + float(bn.eps))
    w = w * scale[:, None, None, None]
    b = beta - mean * scale
    return np.ascontiguousarray(w.transpose(2, 3, 1, 0)), b


def folded_tensors(model: PolicyValueNet) -> list[np.ndarray]:
    """All weight tensors in file order as float64 arrays (already in the artifact index order)."""
    out: list[np.ndarray] = []
    w, b = _fold(model.stem.weight, model.stem_bn)
    out += [w, b]
    for block in model.blocks:
        w1, b1 = _fold(block.conv1.weight, block.bn1)
        w2, b2 = _fold(block.conv2.weight, block.bn2)
        out += [w1, b1, w2, b2]
    out += [
        _f64(model.policy_conv.weight).reshape(-1),  # Wp[in]
        _f64(model.policy_conv.bias).reshape(1),  # bp
        _f64(model.pass_fc.weight).reshape(-1),  # Wpass[in]
        _f64(model.pass_fc.bias).reshape(1),  # bpass
        np.ascontiguousarray(_f64(model.value_fc1.weight).T),  # Wv1[2*in][hidden]
        _f64(model.value_fc1.bias),  # bv1[hidden]
        _f64(model.value_fc2.weight).reshape(-1),  # Wv2[hidden]
        _f64(model.value_fc2.bias).reshape(1),  # bv2
    ]
    return out


def folded_afterstate_tensors(model: AfterstateValueNet) -> list[np.ndarray]:
    """Weight tensors of an afterstate-value network in file order (stem, blocks, value head)."""
    out: list[np.ndarray] = []
    w, b = _fold(model.stem.weight, model.stem_bn)
    out += [w, b]
    for block in model.blocks:
        w1, b1 = _fold(block.conv1.weight, block.bn1)
        w2, b2 = _fold(block.conv2.weight, block.bn2)
        out += [w1, b1, w2, b2]
    out += [
        np.ascontiguousarray(_f64(model.value_fc1.weight).T),  # Wv1[2*in][hidden]
        _f64(model.value_fc1.bias),
        _f64(model.value_fc2.weight).reshape(-1),
        _f64(model.value_fc2.bias).reshape(1),
    ]
    return out


def folded_weights(model: PolicyValueNet | AfterstateValueNet) -> np.ndarray:
    """Flat float64 weight vector in artifact order."""
    tensors = folded_afterstate_tensors(model) if isinstance(model, AfterstateValueNet) else folded_tensors(model)
    return np.concatenate([t.reshape(-1) for t in tensors])


def weight_count(model: PolicyValueNet | AfterstateValueNet) -> int:
    return int(folded_weights(model).size)


def encode_weights(weights: np.ndarray) -> bytes:
    """Little-endian Float32 bytes of a weight vector."""
    return np.ascontiguousarray(weights, dtype="<f4").tobytes()


def validate_architecture(model: PolicyValueNet | AfterstateValueNet, manifest_bytes: int = 0) -> None:
    c = model.channels
    if STEM_INPUT_PLANES != 9:  # pragma: no cover - guards against editing the constant alone
        raise ExportError("stem.in must be 9")
    if not 1 <= c <= MAX_CHANNELS:
        raise ExportError(f"channels must be in 1..{MAX_CHANNELS}, got {c}")
    if not 0 <= model.blocks_count <= MAX_BLOCKS:
        raise ExportError(f"at most {MAX_BLOCKS} residual blocks, got {model.blocks_count}")
    if not 1 <= model.hidden <= MAX_VALUE_HIDDEN:
        raise ExportError(f"value-head hidden must be in 1..{MAX_VALUE_HIDDEN}, got {model.hidden}")
    size = weight_count(model) * 4 + manifest_bytes
    if size > SIZE_CAP_BYTES:
        raise ExportError(f"artifact would be {size} bytes, above the {SIZE_CAP_BYTES} byte cap")


def _js_number(v: float | int) -> int | float:
    """Match JSON.stringify: integral numbers print without a fractional part."""
    if isinstance(v, bool):
        raise ExportError("expected a number")
    if not math.isfinite(v):
        raise ExportError("numbers in the manifest must be finite")
    return int(v) if float(v).is_integer() else float(v)


def serialize_manifest(manifest: dict[str, Any]) -> str:
    """Canonical manifest text (same bytes as `serializeManifest` in `@go-life/learned`)."""
    return json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"


def build_manifest(
    model: PolicyValueNet,
    weight_bytes: bytes,
    *,
    seed: int,
    progress_unit: str = "iteration",
    progress_count: int = 0,
    training_seconds: float = 0,
    pass_min_turn: int = 60,
    supported_sizes: tuple[int, ...] = (19,),
    trained_at: str | None = None,
) -> dict[str, Any]:
    if not (isinstance(seed, int) and 0 <= seed <= 0xFFFFFFFF):
        raise ExportError("seed must be an unsigned 32-bit integer")
    if progress_unit not in ("iteration", "generation"):
        raise ExportError("progress unit must be iteration or generation")
    if progress_count < 0 or training_seconds < 0:
        raise ExportError("progress count and training seconds must be >= 0")
    if pass_min_turn < 0:
        raise ExportError("passMinTurn must be >= 0")
    if not supported_sizes or any(s not in SUPPORTED_SIZES for s in supported_sizes):
        raise ExportError("supportedSizes entries must be 9, 13 or 19")
    if trained_at is None:
        trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    return {
        "formatVersion": MANIFEST_FORMAT_VERSION,
        "kind": "policy-value",
        "player": "rl-bot",
        "supportedSizes": list(supported_sizes),
        "weightsFile": WEIGHTS_FILE,
        "weightBytes": len(weight_bytes),
        "sha256": hashlib.sha256(weight_bytes).hexdigest(),
        "sizeCapBytes": SIZE_CAP_BYTES,
        "seed": seed,
        "trainedAt": trained_at,
        "progress": {
            "unit": progress_unit,
            "count": int(progress_count),
            "trainingSeconds": _js_number(training_seconds),
        },
        "experimental": True,
        "encodingVersion": ENCODING_VERSION,
        "layers": model.layer_specs(),
        "policy": {"passMinTurn": int(pass_min_turn)},
    }


def export_artifact(model: PolicyValueNet, out_dir: str | Path, **fields: Any) -> dict[str, Any]:
    """Fold BatchNorm and write `manifest.json` and `weights.bin` into `out_dir`.

    Keyword fields are those of `build_manifest` (`seed` is required). Raises `ExportError` and writes
    nothing when the model breaks the size cap or architecture limits or has non-finite weights.
    Returns the manifest dict.
    """
    weights = folded_weights(model)
    if not np.all(np.isfinite(weights)):
        raise ExportError("model has non-finite weights")
    data = encode_weights(weights)
    if not np.all(np.isfinite(np.frombuffer(data, dtype="<f4"))):
        raise ExportError("weights overflow Float32")
    manifest = build_manifest(model, data, **fields)
    text = serialize_manifest(manifest)
    text_bytes = text.encode("utf-8")
    validate_architecture(model, len(text_bytes))
    if len(data) + len(text_bytes) > SIZE_CAP_BYTES:
        raise ExportError(f"artifact is {len(data) + len(text_bytes)} bytes, above the {SIZE_CAP_BYTES} byte cap")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / WEIGHTS_FILE).write_bytes(data)
    (out / MANIFEST_FILE).write_bytes(text_bytes)
    return manifest


def build_afterstate_manifest(
    model: AfterstateValueNet,
    weight_bytes: bytes,
    *,
    seed: int,
    radius: int,
    max_candidates: int,
    **fields: Any,
) -> dict[str, Any]:
    """Manifest of kind `afterstate-value`, keys in the order of `serializeManifest`."""
    for name, v, (lo, hi) in (
        ("search.radius", radius, RADIUS_RANGE),
        ("search.maxCandidates", max_candidates, MAX_CANDIDATES_RANGE),
    ):
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            raise ExportError(f"{name} must be an integer in {lo}..{hi}")
    base = build_manifest(model, weight_bytes, seed=seed, **fields)  # type: ignore[arg-type]
    out: dict[str, Any] = {}
    for k, v in base.items():
        if k in ("encodingVersion", "layers", "policy"):
            continue
        out[k] = "afterstate-value" if k == "kind" else v
    out["encodingVersion"] = ENCODING_VERSION
    out["layers"] = model.layer_specs()
    out["search"] = {"radius": radius, "maxCandidates": max_candidates}
    out["policy"] = base["policy"]
    out["valuePerspective"] = VALUE_PERSPECTIVE
    return out


def export_afterstate_artifact(
    model: AfterstateValueNet, out_dir: str | Path, *, radius: int, max_candidates: int, **fields: Any
) -> dict[str, Any]:
    """Fold BatchNorm and write an `afterstate-value` artifact (`manifest.json`, `weights.bin`) into `out_dir`.

    Same checks and byte layout as the TypeScript `exportArtifact`. `fields` are those of
    `build_manifest` (`seed` required). Nothing is written when the export is rejected.
    """
    weights = folded_weights(model)
    if not np.all(np.isfinite(weights)):
        raise ExportError("model has non-finite weights")
    data = encode_weights(weights)
    if not np.all(np.isfinite(np.frombuffer(data, dtype="<f4"))):
        raise ExportError("weights overflow Float32")
    manifest = build_afterstate_manifest(model, data, radius=radius, max_candidates=max_candidates, **fields)
    text_bytes = serialize_manifest(manifest).encode("utf-8")
    validate_architecture(model, len(text_bytes))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / WEIGHTS_FILE).write_bytes(data)
    (out / MANIFEST_FILE).write_bytes(text_bytes)
    return manifest
