"""Neighbor tables, Zobrist keys and the batched game state for the tensor engine.

Everything here is integer or boolean tensors. Cell values match the TypeScript Engine
and ``reference.py``: 0 empty, 1 black, 2 white. ``to_move`` uses the same values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

EMPTY, BLACK, WHITE = 0, 1, 2
BOARD_SIZES = (9, 13, 19)
MAX_POINTS = 19 * 19

# Fixed constant (not the training seed), so Zobrist keys are the same in every run.
ZOBRIST_SEED = 0x676F4C696665

STATUS_PLAYING, STATUS_ENDED = 0, 1


@dataclass(frozen=True)
class Tables:
    """Padded neighbor index tables for one board size on one device.

    ``orth`` is ``[N, 4]`` and ``moore`` is ``[N, 8]``. Missing neighbors (edges) hold the
    sentinel index ``N``, which addresses the extra padding column that callers append
    to ``[B, N]`` tensors before gathering.
    """

    size: int
    n: int
    orth: torch.Tensor
    moore: torch.Tensor


_TABLE_CACHE: dict[tuple[int, str], Tables] = {}


def get_tables(size: int, device: torch.device | str = "cpu") -> Tables:
    if size not in BOARD_SIZES:
        raise ValueError(f"Unsupported board size: {size}")
    dev = torch.device(device)
    key = (size, str(dev))
    cached = _TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    n = size * size
    orth = np.full((n, 4), n, dtype=np.int64)
    moore = np.full((n, 8), n, dtype=np.int64)
    for y in range(size):
        for x in range(size):
            p = y * size + x
            o = 0
            m = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if nx < 0 or ny < 0 or nx >= size or ny >= size:
                        continue
                    q = ny * size + nx
                    moore[p, m] = q
                    m += 1
                    if dx == 0 or dy == 0:
                        orth[p, o] = q
                        o += 1
    tables = Tables(
        size=size,
        n=n,
        orth=torch.from_numpy(orth).to(dev),
        moore=torch.from_numpy(moore).to(dev),
    )
    _TABLE_CACHE[key] = tables
    return tables


def pad_cells(x: torch.Tensor, fill: int = 0) -> torch.Tensor:
    """Append one sentinel column to a ``[B, N]`` tensor."""
    col = torch.full((x.shape[0], 1), fill, dtype=x.dtype, device=x.device)
    return torch.cat([x, col], dim=1)


# ---------------------------------------------------------------- Zobrist


@dataclass(frozen=True)
class ZobristKeys:
    """128-bit keys as two signed int64 halves.

    ``stone`` is ``[2, 3, N]`` (half, cell value, point; cell 0 is all zeros) and ``side``
    is ``[2]``, XORed in when white is to move.
    """

    size: int
    stone: torch.Tensor
    side: torch.Tensor


_ZOBRIST_CACHE: dict[tuple[int, str], ZobristKeys] = {}


def get_zobrist(size: int, device: torch.device | str = "cpu") -> ZobristKeys:
    if size not in BOARD_SIZES:
        raise ValueError(f"Unsupported board size: {size}")
    dev = torch.device(device)
    key = (size, str(dev))
    cached = _ZOBRIST_CACHE.get(key)
    if cached is not None:
        return cached
    info = np.iinfo(np.int64)
    rng = np.random.Generator(np.random.PCG64(ZOBRIST_SEED))
    full = rng.integers(info.min, info.max, size=(2, 3, MAX_POINTS), dtype=np.int64, endpoint=True)
    full[:, 0, :] = 0
    side = rng.integers(info.min, info.max, size=(2,), dtype=np.int64, endpoint=True)
    n = size * size
    keys = ZobristKeys(
        size=size,
        stone=torch.from_numpy(np.ascontiguousarray(full[:, :, :n])).to(dev),
        side=torch.from_numpy(side).to(dev),
    )
    _ZOBRIST_CACHE[key] = keys
    return keys


def xor_reduce(x: torch.Tensor, dim: int) -> torch.Tensor:
    """XOR-reduce an integer tensor along ``dim`` with a halving tree."""
    x = x.movedim(dim, -1)
    n = x.shape[-1]
    if n == 0:
        return torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
    size = 1
    while size < n:
        size *= 2
    if size != n:
        pad = torch.zeros(*x.shape[:-1], size - n, dtype=x.dtype, device=x.device)
        x = torch.cat([x, pad], dim=-1)
    while x.shape[-1] > 1:
        half = x.shape[-1] // 2
        x = torch.bitwise_xor(x[..., :half], x[..., half:])
    return x[..., 0]


def hash_boards(board: torch.Tensor, to_move: torch.Tensor, keys: ZobristKeys) -> torch.Tensor:
    """Position hash of ``[B, N]`` boards with the player to move: ``[B, 2]`` int64."""
    b, n = board.shape
    flat = keys.stone.reshape(2, 3 * n)
    idx = board.long() * n + torch.arange(n, device=board.device, dtype=torch.long)
    per_point = flat[:, idx]  # [2, B, N]
    h = xor_reduce(per_point, dim=2).t()  # [B, 2]
    white = (to_move == WHITE).long().unsqueeze(1)  # [B, 1]
    return h ^ (keys.side.unsqueeze(0) * white)


def position_key_hash(key: str, keys: ZobristKeys) -> torch.Tensor:
    """Hash of a reference position key string such as ``"b:0120..."``: ``[2]`` int64."""
    to_move = BLACK if key.startswith("b:") else WHITE
    cells = [int(c) for c in key[2:]]
    dev = keys.stone.device
    board = torch.tensor([cells], dtype=torch.uint8, device=dev)
    mover = torch.tensor([to_move], dtype=torch.uint8, device=dev)
    return hash_boards(board, mover, keys)[0]


# ---------------------------------------------------------------- GameBatch


@dataclass
class GameBatch:
    """State of ``B`` games of one board size, as tensors on one device."""

    size: int
    board: torch.Tensor  # [B, N] uint8
    to_move: torch.Tensor  # [B] uint8 (1 black, 2 white)
    turn: torch.Tensor  # [B] int32, 1-based turn number
    passes: torch.Tensor  # [B] int32, consecutive passes
    status: torch.Tensor  # [B] uint8 (0 playing, 1 ended)
    winner: torch.Tensor  # [B] uint8 (0 none, 1 black, 2 white, 3 draw)
    hash_table: torch.Tensor  # [B, T, 2] int64, hashes of past positions
    n_hist: torch.Tensor  # [B] int32, used rows of hash_table
    komi: float = 6.5
    life_activation_turn: int = 15

    @property
    def batch(self) -> int:
        return self.board.shape[0]

    @property
    def device(self) -> torch.device:
        return self.board.device

    @property
    def tables(self) -> Tables:
        return get_tables(self.size, self.device)

    @property
    def zobrist(self) -> ZobristKeys:
        return get_zobrist(self.size, self.device)

    @staticmethod
    def new(
        batch: int,
        size: int = 19,
        *,
        device: torch.device | str = "cpu",
        komi: float = 6.5,
        life_activation_turn: int = 15,
        max_turns: int = 300,
    ) -> "GameBatch":
        """``batch`` empty games, black to move, turn 1."""
        n = size * size
        dev = torch.device(device)
        board = torch.zeros((batch, n), dtype=torch.uint8, device=dev)
        return GameBatch.from_boards(
            board,
            size=size,
            komi=komi,
            life_activation_turn=life_activation_turn,
            max_turns=max_turns,
        )

    @staticmethod
    def from_boards(
        board: torch.Tensor,
        *,
        size: int,
        to_move: Optional[torch.Tensor] = None,
        turn: Optional[torch.Tensor] = None,
        passes: Optional[torch.Tensor] = None,
        history: Optional[Sequence[Sequence[str]]] = None,
        komi: float = 6.5,
        life_activation_turn: int = 15,
        max_turns: int = 300,
    ) -> "GameBatch":
        """Build a batch from boards. ``history`` is per-game reference position keys.

        Without ``history`` the table holds only the hash of the given position.
        """
        dev = board.device
        b, n = board.shape
        if n != size * size:
            raise ValueError(f"board has {n} points, expected {size * size}")
        board = board.to(torch.uint8)
        if to_move is None:
            to_move = torch.full((b,), BLACK, dtype=torch.uint8, device=dev)
        if turn is None:
            turn = torch.ones((b,), dtype=torch.int32, device=dev)
        if passes is None:
            passes = torch.zeros((b,), dtype=torch.int32, device=dev)
        keys = get_zobrist(size, dev)
        rows = max_turns + 1
        if history is not None:
            rows = max(rows, max((len(h) for h in history), default=0) + 1)
        table = torch.zeros((b, rows, 2), dtype=torch.int64, device=dev)
        n_hist = torch.zeros((b,), dtype=torch.int32, device=dev)
        if history is None:
            table[:, 0] = hash_boards(board, to_move.to(torch.uint8), keys)
            n_hist += 1
        else:
            for g, keys_g in enumerate(history):
                for i, key in enumerate(keys_g):
                    table[g, i] = position_key_hash(key, keys)
                n_hist[g] = len(keys_g)
        return GameBatch(
            size=size,
            board=board,
            to_move=to_move.to(torch.uint8),
            turn=turn.to(torch.int32),
            passes=passes.to(torch.int32),
            status=torch.zeros((b,), dtype=torch.uint8, device=dev),
            winner=torch.zeros((b,), dtype=torch.uint8, device=dev),
            hash_table=table,
            n_hist=n_hist,
            komi=komi,
            life_activation_turn=life_activation_turn,
        )

    def current_hash(self) -> torch.Tensor:
        """Hash of the current position: ``[B, 2]`` int64."""
        return hash_boards(self.board, self.to_move, self.zobrist)
