"""Model export: BatchNorm folding, artifact bytes, size cap, and loading in the TypeScript loader."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from export import (
    SIZE_CAP_BYTES,
    ExportError,
    export_artifact,
    folded_tensors,
    serialize_manifest,
)
from model import PolicyValueNet

TRAINING_DIR = Path(__file__).resolve().parents[2]


def randomized_net(channels: int, blocks: int, hidden: int, seed: int) -> PolicyValueNet:
    """Net with non-trivial BatchNorm statistics, in eval mode."""
    torch.manual_seed(seed)
    net = PolicyValueNet(channels, blocks, hidden)
    net.train()
    with torch.no_grad():
        for _ in range(3):
            net(torch.randn(4, 9, 7, 7))
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.3, 0.3)
    return net.eval()


def numpy_forward(tensors: list[np.ndarray], channels: int, blocks: int, hidden: int, x: np.ndarray):
    """Independent float64 forward pass over the folded tensors (the browser network, in numpy)."""
    n = x.shape[-1]
    it = iter(tensors)

    def conv(a: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        pad = np.pad(a, ((0, 0), (1, 1), (1, 1)))
        out = np.zeros((w.shape[3], n, n)) + b[:, None, None]
        for ky in range(3):
            for kx in range(3):
                out += np.einsum("ik,iyx->kyx", w[ky, kx], pad[:, ky : ky + n, kx : kx + n])
        return out

    cur = np.maximum(conv(x, next(it), next(it)), 0)
    for _ in range(blocks):
        w1, b1, w2, b2 = next(it), next(it), next(it), next(it)
        cur = np.maximum(conv(np.maximum(conv(cur, w1, b1), 0), w2, b2) + cur, 0)
    wp, bp, wpass, bpass = next(it), next(it), next(it), next(it)
    logits = np.einsum("c,cyx->yx", wp, cur) + bp[0]
    mean = cur.mean(axis=(1, 2))
    mx = cur.max(axis=(1, 2))
    pas = float(wpass @ mean + bpass[0])
    wv1, bv1, wv2, bv2 = next(it), next(it), next(it), next(it)
    h = np.maximum(np.concatenate([mean, mx]) @ wv1 + bv1, 0)
    return logits, pas, float(np.tanh(h @ wv2 + bv2[0]))


@pytest.mark.parametrize("blocks,channels", [(0, 4), (1, 8), (2, 6)])
def test_folded_export_matches_pytorch_eval(blocks: int, channels: int):
    net = randomized_net(channels, blocks, 16, seed=7)
    x = torch.randn(1, 9, 9, 9)
    with torch.no_grad():
        logits, pas, value = net(x)
    tensors = folded_tensors(net)
    f_logits, f_pass, f_value = numpy_forward(tensors, channels, blocks, 16, x[0].double().numpy())
    assert np.max(np.abs(f_logits - logits[0].double().numpy())) < 1e-5 or np.allclose(
        f_logits, logits[0].numpy(), atol=1e-5
    )
    assert abs(f_pass - float(pas[0])) < 1e-5
    assert abs(f_value - float(value[0])) < 1e-5


def test_export_writes_consistent_artifact(tmp_path: Path):
    net = randomized_net(8, 1, 16, seed=3)
    manifest = export_artifact(net, tmp_path, seed=5, trained_at="2024-01-02T03:04:05.000Z", training_seconds=12.5)
    data = (tmp_path / "weights.bin").read_bytes()
    text = (tmp_path / "manifest.json").read_text(encoding="utf-8")
    assert manifest["weightBytes"] == len(data)
    assert manifest["sha256"] == hashlib.sha256(data).hexdigest()
    assert manifest["experimental"] is True
    assert text == serialize_manifest(manifest) and text.endswith("}\n")
    assert len(data) + len(text.encode()) <= SIZE_CAP_BYTES


def test_export_enforces_size_cap_and_limits(tmp_path: Path):
    with pytest.raises(ValueError):
        PolicyValueNet(channels=33)
    net = PolicyValueNet(32, 4, 32)
    net.blocks_count = 5  # break the architecture limit after construction
    with pytest.raises(ExportError, match="residual blocks"):
        export_artifact(net, tmp_path / "a", seed=1)
    net = PolicyValueNet(8, 1, 16)
    net.hidden = 65
    with pytest.raises(ExportError, match="hidden"):
        export_artifact(net, tmp_path / "b", seed=1)
    with pytest.raises(ExportError, match="seed"):
        export_artifact(PolicyValueNet(8, 1, 16), tmp_path / "c", seed=-1)
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists() and not (tmp_path / "c").exists()


def test_default_architecture_fits_cap(tmp_path: Path):
    manifest = export_artifact(PolicyValueNet(), tmp_path, seed=1)
    assert manifest["weightBytes"] + len((tmp_path / "manifest.json").read_bytes()) <= SIZE_CAP_BYTES


def test_golden_artifact_layout_matches(golden):
    """The committed TS artifact has the same weight count as the Python exporter for the same layers."""
    g = golden("artifact")
    net = PolicyValueNet(g["network"]["channels"], g["network"]["blocks"], g["network"]["layers"][-1]["hidden"])
    assert net.layer_specs() == g["network"]["layers"]
    assert sum(t.size for t in folded_tensors(net)) * 4 == g["weightBytes"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_exported_artifact_loads_in_typescript(tmp_path: Path):
    net = randomized_net(8, 2, 16, seed=11)
    export_artifact(net, tmp_path / "art", seed=9)
    rng = np.random.default_rng(1)
    cases = []
    for size in (9, 13):
        x = (rng.random((9, size, size)) < 0.3).astype(np.float32)
        cases.append({"size": size, "input": x.reshape(-1).tolist()})
    (tmp_path / "inputs.json").write_text(json.dumps(cases))
    helper = Path(__file__).with_name("ts_load_check.ts")
    proc = subprocess.run(
        ["node", "--import", "tsx", str(helper), str(tmp_path / "art"), str(tmp_path / "inputs.json")],
        cwd=TRAINING_DIR,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["ok"], result
    for case, out in zip(cases, result["outputs"]):
        x = torch.tensor(case["input"], dtype=torch.float32).reshape(1, 9, case["size"], case["size"])
        with torch.no_grad():
            logits, pas, value = net(x)
        assert np.allclose(out["logits"], logits[0].reshape(-1).numpy(), atol=1e-4)
        assert abs(out["pass"] - float(pas[0])) < 1e-4
        assert abs(out["value"] - float(value[0])) < 1e-4
