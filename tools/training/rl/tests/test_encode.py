"""Unit tests for ``pyengine.encode`` against the golden encoder vectors (CPU and CUDA)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pyengine.board import BLACK, WHITE, GameBatch
from pyengine.encode import (
    ENC_V1_VERSION,
    EncodingVersionMismatch,
    bytes_per_bit_plane,
    check_encoding_version,
    encode_expanded,
    encode_packed,
    expand_packed,
    pack_bits,
    unpack_bits,
)


def _batch_from_vector(v: dict, device: torch.device) -> GameBatch:
    cells = [int(c) for c in v["board"]]
    board = torch.tensor([cells], dtype=torch.uint8, device=device)
    to_move = torch.tensor([BLACK if v["toMove"] == "black" else WHITE], dtype=torch.uint8, device=device)
    turn = torch.tensor([v["turnNumber"]], dtype=torch.int32, device=device)
    passes = torch.tensor([v["consecutivePasses"]], dtype=torch.int32, device=device)
    return GameBatch.from_boards(
        board,
        size=v["size"],
        to_move=to_move,
        turn=turn,
        passes=passes,
        life_activation_turn=v["lifeActivationTurn"],
    )


def test_golden_encoder_vectors_bit_exact(golden, device):
    vectors = golden("encoder")
    assert vectors
    for i, v in enumerate(vectors):
        batch = _batch_from_vector(v, device)
        bits, scalars = encode_packed(batch)
        assert bits.shape == (1, 4, bytes_per_bit_plane(v["size"]))
        assert bits.cpu().numpy().tobytes() == bytes.fromhex(v["packed"]["bits"]), f"bits, vector {i}"

        want_scalars = np.asarray(v["packed"]["scalars"], dtype=np.float32)
        got_scalars = scalars.cpu().numpy()[0]
        # Compare raw bytes so the check is bit exact (including the sign of zero).
        assert got_scalars.tobytes() == want_scalars.tobytes(), (
            f"scalars, vector {i}: {got_scalars} vs {want_scalars}"
        )

        expanded = encode_expanded(batch).cpu().numpy()
        assert expanded.shape == (1, 9, v["size"] ** 2)
        want = np.frombuffer(bytes.fromhex(v["expanded"]), dtype="<f4")
        assert expanded[0].reshape(-1).astype("<f4").tobytes() == want.tobytes(), f"expanded, vector {i}"


def test_pack_bits_is_lsb_first():
    mask = torch.zeros((1, 20), dtype=torch.bool)
    for i in (0, 7, 8, 9, 19):
        mask[0, i] = True
    packed = pack_bits(mask)[0].tolist()
    assert packed == [0b10000001, 0b00000011, 0b00001000]
    assert unpack_bits(pack_bits(mask), 20).bool().equal(mask)


def test_batching_matches_single_games(golden):
    vectors = [v for v in golden("encoder") if v["size"] == 9][:6]
    rows = []
    for v in vectors:
        bits, scalars = encode_packed(_batch_from_vector(v, torch.device("cpu")))
        rows.append((bits, scalars))
    board = torch.tensor([[int(c) for c in v["board"]] for v in vectors], dtype=torch.uint8)
    batch = GameBatch.from_boards(
        board,
        size=9,
        to_move=torch.tensor([BLACK if v["toMove"] == "black" else WHITE for v in vectors], dtype=torch.uint8),
        turn=torch.tensor([v["turnNumber"] for v in vectors], dtype=torch.int32),
        passes=torch.tensor([v["consecutivePasses"] for v in vectors], dtype=torch.int32),
        life_activation_turn=vectors[0]["lifeActivationTurn"],
    )
    bits, scalars = encode_packed(batch)
    for i, (b1, s1) in enumerate(rows):
        assert torch.equal(bits[i : i + 1], b1)
        assert torch.equal(scalars[i : i + 1], s1)
    assert torch.equal(expand_packed(bits, scalars, 9), encode_expanded(batch))


def test_version_mismatch_names_both_versions():
    check_encoding_version(ENC_V1_VERSION)
    with pytest.raises(EncodingVersionMismatch) as err:
        check_encoding_version("enc-v2")
    assert "enc-v2" in str(err.value) and "enc-v1" in str(err.value)
