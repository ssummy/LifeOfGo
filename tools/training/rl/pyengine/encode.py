"""Batched ``enc-v1`` encoder (port of ``packages/learned/src/encoding/enc-v1.ts``).

A position is encoded relative to the side to move as 4 packed bit planes, 4 scalars and,
after expansion, a 9 plane tensor laid out ``[plane][y][x]``.

Bit planes are packed LSB first: point ``i`` is bit ``i & 7`` of byte ``i >> 3``.
Packed bit planes (in order): own stones, enemy stones, own stones after one Life
generation, enemy stones after one Life generation.
Scalars (in order): to-move is black, Life active, clamped ``(t - L) / 100``, passes / 2.
"""

from __future__ import annotations

from typing import Tuple

import torch

from .board import BLACK, GameBatch, get_tables
from .life import life_generation

ENC_V1_VERSION = "enc-v1"
PLANES = 9
PACKED_BIT_PLANES = 4
PACKED_SCALARS = 4

# (expanded plane, kind, index) exactly as PACKED_LAYOUT in enc-v1.ts.
PACKED_LAYOUT: Tuple[Tuple[int, str, int], ...] = (
    (0, "bits", 0),
    (1, "bits", 1),
    (2, "ones", 0),
    (3, "scalar", 0),
    (4, "scalar", 1),
    (5, "scalar", 2),
    (6, "scalar", 3),
    (7, "bits", 2),
    (8, "bits", 3),
)


class EncodingVersionMismatch(ValueError):
    """Raised when a manifest or artifact names a different encoding version."""


def check_encoding_version(found: str, expected: str = ENC_V1_VERSION) -> None:
    """Raise with a message naming both versions unless they are equal."""
    if found != expected:
        raise EncodingVersionMismatch(
            f"encoding version mismatch: found '{found}', this build supports '{expected}'"
        )


def bytes_per_bit_plane(size: int) -> int:
    """``ceil(size * size / 8)``: 46 for 19x19."""
    return (size * size + 7) // 8


def pack_bits(mask: torch.Tensor) -> torch.Tensor:
    """Pack a ``[..., N]`` bool tensor into ``[..., ceil(N / 8)]`` uint8, LSB first."""
    n = mask.shape[-1]
    nbytes = (n + 7) // 8
    pad = nbytes * 8 - n
    if pad:
        zeros = torch.zeros(*mask.shape[:-1], pad, dtype=torch.bool, device=mask.device)
        mask = torch.cat([mask, zeros], dim=-1)
    grouped = mask.reshape(*mask.shape[:-1], nbytes, 8).to(torch.int32)
    weights = (1 << torch.arange(8, device=mask.device, dtype=torch.int32))
    return (grouped * weights).sum(dim=-1).to(torch.uint8)


def unpack_bits(packed: torch.Tensor, n: int) -> torch.Tensor:
    """Inverse of :func:`pack_bits`: ``[..., nbytes]`` uint8 to ``[..., n]`` uint8 of 0/1."""
    shifts = torch.arange(8, device=packed.device, dtype=torch.int32)
    bits = (packed.to(torch.int32).unsqueeze(-1) >> shifts) & 1
    return bits.reshape(*packed.shape[:-1], packed.shape[-1] * 8)[..., :n].to(torch.uint8)


def encode_packed_tensors(
    board: torch.Tensor,
    to_move: torch.Tensor,
    turn: torch.Tensor,
    passes: torch.Tensor,
    size: int,
    life_activation_turn: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Packed encoding of ``[B, N]`` boards.

    Returns ``bits`` ``[B, 4, bytes_per_bit_plane(size)]`` uint8 and ``scalars`` ``[B, 4]`` float32.
    """
    tables = get_tables(size, board.device)
    own = torch.where(to_move == BLACK, 1, 2).to(board.dtype).unsqueeze(1)  # [B, 1]
    enemy = 3 - own
    nxt = life_generation(board, tables)
    planes = torch.stack([board == own, board == enemy, nxt == own, nxt == enemy], dim=1)
    bits = pack_bits(planes)

    t = turn.to(torch.float64)
    big_l = float(life_activation_turn)
    scalars = torch.stack(
        [
            (to_move == BLACK).to(torch.float64),
            (t >= big_l).to(torch.float64),
            ((t - big_l) / 100.0).clamp(-1.0, 1.0),
            passes.to(torch.float64) / 2.0,
        ],
        dim=1,
    ).to(torch.float32)
    return bits, scalars


def encode_packed(batch: GameBatch) -> Tuple[torch.Tensor, torch.Tensor]:
    """Packed encoding of a :class:`GameBatch`: ``(bits [B, 4, bpp] uint8, scalars [B, 4] float32)``."""
    return encode_packed_tensors(
        batch.board, batch.to_move, batch.turn, batch.passes, batch.size, batch.life_activation_turn
    )


def expand_packed(bits: torch.Tensor, scalars: torch.Tensor, size: int) -> torch.Tensor:
    """Expand packed planes into a ``[B, 9, N]`` float32 tensor (``[plane][y][x]`` flattened)."""
    n = size * size
    unpacked = unpack_bits(bits, n).to(torch.float32)  # [B, 4, N]
    b = bits.shape[0]
    planes = []
    for _, kind, index in PACKED_LAYOUT:
        if kind == "bits":
            planes.append(unpacked[:, index])
        elif kind == "ones":
            planes.append(torch.ones((b, n), dtype=torch.float32, device=bits.device))
        else:
            planes.append(scalars[:, index].unsqueeze(1).expand(b, n))
    return torch.stack(planes, dim=1).contiguous()


def encode_expanded(batch: GameBatch) -> torch.Tensor:
    """Expanded ``enc-v1`` tensor of a :class:`GameBatch`: ``[B, 9, N]`` float32."""
    bits, scalars = encode_packed(batch)
    return expand_packed(bits, scalars, batch.size)
