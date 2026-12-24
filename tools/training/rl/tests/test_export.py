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
from afterstate import AfterstateValueNet, afterstates, candidate_sets, encode_afterstates, with_pass
from export import export_afterstate_artifact, folded_afterstate_tensors
from model import BN_EPS, PolicyValueNet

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


# ---------------------------------------------------------------- afterstate-value artifact


def randomized_afterstate_net(channels: int, blocks: int, hidden: int, seed: int) -> AfterstateValueNet:
    torch.manual_seed(seed)
    net = AfterstateValueNet(channels, blocks, hidden)
    net.train()
    with torch.no_grad():
        for _ in range(3):
            net(torch.randn(4, 9, 49))
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.3, 0.3)
    return net.eval()


def net_from_folded(layers: list[dict], weights: np.ndarray) -> AfterstateValueNet:
    """Afterstate network whose BatchNorm is the identity, from folded weights in artifact order."""
    channels = layers[0]["out"]
    blocks = sum(1 for layer in layers if layer["kind"] == "res-block")
    hidden = layers[-1]["hidden"]
    net = AfterstateValueNet(channels, blocks, hidden).eval()
    pos = 0

    def take(*shape: int) -> torch.Tensor:
        nonlocal pos
        count = int(np.prod(shape))
        out = torch.tensor(weights[pos : pos + count], dtype=torch.float32).reshape(*shape)
        pos += count
        return out

    def conv(c_in: int, c_out: int, conv_mod: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d) -> None:
        w = take(3, 3, c_in, c_out)
        b = take(c_out)
        conv_mod.weight.data = w.permute(3, 2, 0, 1).contiguous()
        bn.weight.data.fill_(float(np.sqrt(1.0 + BN_EPS)))  # scale = gamma / sqrt(var + eps) = 1
        bn.bias.data = b
        bn.running_mean.zero_()
        bn.running_var.fill_(1.0)

    with torch.no_grad():
        conv(9, channels, net.stem, net.stem_bn)
        for block in net.blocks:
            conv(channels, channels, block.conv1, block.bn1)
            conv(channels, channels, block.conv2, block.bn2)
        net.value_fc1.weight.data = take(2 * channels, hidden).T.contiguous()
        net.value_fc1.bias.data = take(hidden)
        net.value_fc2.weight.data = take(hidden).reshape(1, hidden)
        net.value_fc2.bias.data = take(1)
    assert pos == weights.size
    return net


def test_afterstate_export_matches_eval_and_manifest_layout(tmp_path: Path):
    net = randomized_afterstate_net(8, 2, 16, seed=4)
    manifest = export_afterstate_artifact(
        net, tmp_path, seed=7, radius=2, max_candidates=16, pass_min_turn=60,
        supported_sizes=(9, 19), trained_at="2024-01-02T03:04:05.000Z", training_seconds=1.5,
    )
    assert list(manifest) == [
        "formatVersion", "kind", "player", "supportedSizes", "weightsFile", "weightBytes", "sha256",
        "sizeCapBytes", "seed", "trainedAt", "progress", "experimental", "encodingVersion", "layers",
        "search", "policy", "valuePerspective",
    ]
    assert manifest["kind"] == "afterstate-value" and manifest["experimental"] is True
    assert manifest["valuePerspective"] == "to-move-negated"
    assert [layer["kind"] for layer in manifest["layers"]] == ["stem", "res-block", "res-block", "value-head"]
    data = (tmp_path / "weights.bin").read_bytes()
    text = (tmp_path / "manifest.json").read_text(encoding="utf-8")
    assert manifest["weightBytes"] == len(data) and manifest["sha256"] == hashlib.sha256(data).hexdigest()
    assert text == serialize_manifest(manifest)
    # The artifact weights reproduce the PyTorch eval output (identity-BN reload of the folded weights).
    folded = np.frombuffer(data, dtype="<f4").astype(np.float64)
    reloaded = net_from_folded(manifest["layers"], folded)
    x = torch.rand(5, 9, 49)
    with torch.no_grad():
        assert np.allclose(net(x).numpy(), reloaded(x).numpy(), atol=1e-5)
    assert len(folded) == sum(t.size for t in folded_afterstate_tensors(net))


def test_afterstate_export_rejects_bad_fields(tmp_path: Path):
    net = AfterstateValueNet(4, 1, 8)
    for kwargs in ({"radius": 0, "max_candidates": 8}, {"radius": 5, "max_candidates": 8},
                   {"radius": 2, "max_candidates": 0}, {"radius": 2, "max_candidates": 129}):
        with pytest.raises(ExportError, match="search"):
            export_afterstate_artifact(net, tmp_path / "x", seed=1, **kwargs)
    net.blocks_count = 5
    with pytest.raises(ExportError, match="residual blocks"):
        export_afterstate_artifact(net, tmp_path / "x", seed=1, radius=2, max_candidates=8)
    assert not (tmp_path / "x").exists()


def test_afterstate_golden_network_values_and_artifact(golden):
    """Python forward of the golden fixture network equals the TypeScript values within 1e-5."""
    from test_afterstate import _batch

    g = golden("afterstate")
    vn = g["valueNet"]
    weights = np.frombuffer(bytes.fromhex(vn["weights"]), dtype="<f4").astype(np.float64)
    assert len(weights) * 4 == vn["weightBytes"]
    net = net_from_folded(vn["network"]["layers"], weights)
    assert net.layer_specs() == vn["network"]["layers"] == vn["manifest"]["layers"]
    checked = 0
    for size in (9, 19):
        cases = [c for c in g["cases"] if c["size"] == size]
        batch = _batch(cases, size, g["lifeActivationTurn"], torch.device("cpu"))
        cands = candidate_sets(batch, cases[0]["radius"], cases[0]["cap"])
        after = afterstates(batch, with_pass(cands, size * size))
        expanded = encode_afterstates(after)
        k = cases[0]["cap"] + 1
        with torch.no_grad():
            values = net(expanded).numpy()
        for i, c in enumerate(cases):
            for j, want in enumerate(c["afterstates"]):
                if "value" in want:
                    assert abs(float(values[i * k + j]) - want["value"]) < 1e-5, f"value {size}/{i}/{j}"
                    checked += 1
                else:
                    assert not want["legal"] or want["terminal"]
    assert checked > 50
    # Re-exporting the identity-BN network reproduces the golden weights (Float32 rounding only).
    assert np.allclose(np.concatenate([t.reshape(-1) for t in folded_afterstate_tensors(net)]), weights, atol=1e-6)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_afterstate_artifact_loads_in_typescript_with_equal_bytes(tmp_path: Path):
    net = randomized_afterstate_net(8, 2, 16, seed=12)
    export_afterstate_artifact(
        net, tmp_path / "art", seed=9, radius=3, max_candidates=24, pass_min_turn=45,
        supported_sizes=(9, 13, 19), progress_count=3, training_seconds=12.5,
        trained_at="2024-05-06T07:08:09.000Z",
    )
    rng = np.random.default_rng(2)
    cases = []
    for size in (9, 13, 19):
        x = (rng.random((9, size, size)) < 0.3).astype(np.float32)
        cases.append({"size": size, "input": x.reshape(-1).tolist()})
    (tmp_path / "inputs.json").write_text(json.dumps(cases))
    helper = Path(__file__).with_name("ts_afterstate_check.ts")
    proc = subprocess.run(
        ["node", "--import", "tsx", str(helper), str(tmp_path / "art"), str(tmp_path / "inputs.json")],
        cwd=TRAINING_DIR, capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["ok"], result
    assert result["bytesEqual"] == {"weights": True, "manifest": True}
    for case, got in zip(cases, result["values"]):
        x = torch.tensor(case["input"], dtype=torch.float32).reshape(1, 9, case["size"], case["size"])
        with torch.no_grad():
            want = float(net(x)[0])
        assert abs(got - want) < 1e-5
