"""Batched self-play on the tensor engine (Requirements 6.3, 6.4, 6.13, 20.1 to 20.7).

``run`` plays ``gamesPerIteration`` games as Game_Batches of ``gameBatchWidth`` games. At every ply it
encodes all active games, evaluates the network once for all of them, masks the policy with the
placements (occupied points) and the pass rule, samples one action per game from
``softmax(logits / temperature)`` and applies the actions with ``pyengine.rules.apply_actions``.
A sampled placement that the engine rejects (suicide, superko) is removed from that game's candidate
set and the draw is repeated, which gives the masked softmax of ``sampleRlMove``. After
``selfPlay.resampleLimit`` rejections the exact legal mask of that game is computed once, so the
remaining draws cannot be rejected. When no placement remains the game passes.

Randomness: game ``g`` draws from its own ``Mulberry32`` stream seeded ``derive_seed(seed, iteration, g)``,
one draw per sampling round, so the samples of a game depend on the seed, the iteration, the game
index and the network only, not on which other games share the batch (Requirement 20.3).

Modes (``mode``): ``"refill"`` replaces a finished game by the next game index in the same slot, and
``"drain"`` runs each Game_Batch until all of its games finish. Samples are returned in memory, ordered by
game index and ply. ``resign`` is never played. A game that reaches ``maxTurns`` is scored with the
area score.

Openings (Requirement 22.19 to 22.27): when ``openings`` (an ``OpeningStates`` cache) is given and
``open_share > 0``, ``start_game`` decides per game with ``choose_opening`` whether the slot starts from a
cached Opening_Position (board, side, turn, passes, status and superko hash history are copied). Opening
plies produce no samples. The temperature schedule counts network plies; the pass rule and ``maxTurns``
use the Engine turn, which includes the opening plies. With share 0 or no cache the code path and the
output are those of the empty-board run, and the library is never read.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from data import dtype_from_header
from phase_times import PhaseTimes
from pyengine.board import BLACK, STATUS_ENDED, STATUS_PLAYING, GameBatch, hash_boards
from pyengine.encode import (
    PACKED_BIT_PLANES,
    PACKED_SCALARS,
    bytes_per_bit_plane,
    encode_packed_tensors,
    expand_packed,
)
from pyengine.legal import _select, legal_mask_full
from pyengine.rules import PASS, PLACE, apply_actions
from pyengine.score import WINNER_BLACK, WINNER_DRAW, WINNER_WHITE, area_winner

OPENING_TAG = 0x4F50454E  # packages/learned/src/constants.ts
MODES = ("refill", "drain")
MIN_TEMPERATURE = 1e-3
SAMPLE_FLAG_PASS_ALLOWED = 1
_M32 = 0xFFFFFFFF


# ---------------------------------------------------------------- seeds and streams


def _imul(a: int, b: int) -> int:
    return (a * b) & _M32


def _fmix32(h: int) -> int:
    h &= _M32
    h ^= h >> 16
    h = _imul(h, 0x85EBCA6B)
    h ^= h >> 13
    h = _imul(h, 0xC2B2AE35)
    h ^= h >> 16
    return h & _M32


def derive_seed(*ints: int) -> int:
    """Port of ``deriveSeed`` in ``packages/learned/src/rng.ts`` (unsigned 32-bit)."""
    h = 0x9E3779B9
    for v in ints:
        h = _fmix32((h ^ (int(v) & _M32)) + 0x7F4A7C15)
        h = _fmix32(_imul(h, 0x2545F491) ^ (h >> 15))
    return _fmix32(h ^ len(ints))


class Mulberry32:
    """Port of ``Mulberry32`` in ``packages/learned/src/rng.ts``."""

    def __init__(self, seed: int) -> None:
        self.state = seed & _M32

    def next(self) -> float:
        self.state = (self.state + 0x6D2B79F5) & _M32
        t = self.state
        t = _imul(t ^ (t >> 15), t | 1)
        t ^= (t + _imul(t ^ (t >> 7), t | 61)) & _M32
        return ((t ^ (t >> 14)) & _M32) / 4294967296.0


def choose_opening(seed: int, iteration: int, game_index: int, share: float, count: int) -> int | None:
    """Port of ``chooseOpening`` in ``tools/training/src/openings/choose.ts``.

    Returns the index of the Opening_Position, or ``None`` for the empty board. Draw 1 decides
    (``u1 >= share`` means empty board), draw 2 picks the index. Uses its own stream only.
    """
    rng = Mulberry32(derive_seed(seed, iteration, game_index, OPENING_TAG))
    u1 = rng.next()
    if not (u1 < share) or count <= 0:
        return None
    u2 = rng.next()
    return min(count - 1, int(np.floor(u2 * count)))


# ---------------------------------------------------------------- record format


def sample_dtype(size: int) -> np.dtype:
    """Record dtype identical to ``sampleFields(size)`` in ``samples.ts``."""
    bpp = bytes_per_bit_plane(size)
    spec = [
        ("bits", "uint8", PACKED_BIT_PLANES * bpp, 1),
        ("scalars", "float32", PACKED_SCALARS, 4),
        ("action", "int16", 1, 2),
        ("reward", "int8", 1, 1),
        ("temperature", "float32", 1, 4),
        ("flags", "uint8", 1, 1),
    ]
    fields, offset = [], 0
    for name, type_, count, width in spec:
        fields.append({"name": name, "type": type_, "count": count, "offset": offset})
        offset += width * count
    return dtype_from_header({"fields": fields, "recordSize": offset})


# ---------------------------------------------------------------- result


@dataclass
class SelfPlayResult:
    samples: np.ndarray  # structured records, ordered by game index then ply
    games: int = 0
    positions: int = 0
    black_wins: int = 0
    white_wins: int = 0
    draws: int = 0
    truncated: int = 0  # games stopped at maxTurns
    occupancy: float = 0.0  # mean active games / batch rows over all plies
    game_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    game_lengths: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    game_winners: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    # Per game (aligned with game_ids): Engine plies at the end, plies of the Opening_Position.
    game_total_plies: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    game_opening_plies: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def mean_length(self) -> float:
        """Mean number of recorded (network) plies per game."""
        return float(self.positions) / self.games if self.games else 0.0

    @property
    def opening_games(self) -> int:
        return int((self.game_opening_plies > 0).sum())

    @property
    def mean_total_plies(self) -> float:
        """Mean game length in Engine plies, including the Opening_Position plies."""
        return float(self.game_total_plies.mean()) if self.games else 0.0

    def stats(self) -> dict[str, Any]:
        """Per-iteration statistics for the log."""
        return {
            "openingGames": self.opening_games,
            "meanTotalPlies": self.mean_total_plies,
            "games": self.games,
            "positions": self.positions,
            "meanGameLength": self.mean_length,
            "blackWins": self.black_wins,
            "whiteWins": self.white_wins,
            "draws": self.draws,
            "truncatedGames": self.truncated,
            "batchOccupancy": self.occupancy,
        }


# ---------------------------------------------------------------- one Game_Batch run


def _reset_slots(batch: GameBatch, slots: torch.Tensor) -> None:
    """Replace the games in ``slots`` ([K] long) by fresh empty games."""
    batch.board[slots] = 0
    batch.to_move[slots] = BLACK
    batch.turn[slots] = 1
    batch.passes[slots] = 0
    batch.status[slots] = STATUS_PLAYING
    batch.winner[slots] = 0
    batch.n_hist[slots] = 1
    batch.hash_table[slots] = 0
    empty = torch.zeros((1, batch.board.shape[1]), dtype=torch.uint8, device=batch.device)
    first = hash_boards(empty, torch.full((1,), BLACK, dtype=torch.uint8, device=batch.device), batch.zobrist)
    batch.hash_table[slots, 0] = first[0]


def _play(
    net: torch.nn.Module,
    cfg: dict[str, Any],
    seed: int,
    iteration: int,
    game_ids: list[int],
    width: int,
    refill: bool,
    dev: torch.device,
    pt: PhaseTimes,
    openings: Any = None,
    open_share: float = 0.0,
) -> dict[str, Any]:
    game = cfg["game"]
    sp = cfg["selfPlay"]
    size = int(game["size"])
    n = size * size
    life = int(game["lifeActivationTurn"])
    max_turns = int(cfg["maxTurns"])
    pass_min = int(cfg["passMinTurn"])
    limit = int(sp["resampleLimit"])

    rows = min(width, len(game_ids))
    batch = GameBatch.new(
        rows, size, device=dev, komi=float(game["komi"]), life_activation_turn=life, max_turns=max_turns
    )
    queue = deque(game_ids)
    slot_game = np.full(rows, -1, dtype=np.int64)
    streams: dict[int, Mulberry32] = {}
    use_openings = openings is not None and open_share > 0 and openings.count > 0
    net_plies = np.zeros(rows, dtype=np.int64)  # plies played by the network in each slot
    opening_ply = np.zeros(rows, dtype=np.int64)  # plies of the Opening_Position in each slot
    slot_open = np.full(rows, -1, dtype=np.int64)  # cached opening row per slot, -1 for the empty board
    opening_of: dict[int, int] = {}
    total_plies: dict[int, int] = {}
    net_of: dict[int, int] = {}

    def start_game(slot: int) -> None:
        """Take the next game index into ``slot`` and decide its start (empty board or opening)."""
        g = queue.popleft()
        slot_game[slot] = g
        streams[g] = Mulberry32(derive_seed(seed, iteration, g))
        net_plies[slot] = 0
        opening_ply[slot] = 0
        slot_open[slot] = -1
        if use_openings:
            k = choose_opening(seed, iteration, g, open_share, openings.count)
            if k is not None:
                slot_open[slot] = k
                opening_ply[slot] = int(openings.ply[k])

    def install_openings(slots: list[int]) -> None:
        """Copy the cached opening states, including the hash history, into the slots that have one."""
        for s in slots:
            k = int(slot_open[s])
            if k < 0:
                continue
            ply = int(openings.ply[k])
            batch.board[s] = openings.board[k].to(dev)
            batch.to_move[s] = openings.to_move[k].to(dev)
            batch.turn[s] = openings.turn[k].to(dev)
            batch.passes[s] = openings.passes[k].to(dev)
            batch.status[s] = openings.status[k].to(dev)
            batch.winner[s] = 0
            batch.n_hist[s] = openings.n_hist[k].to(dev)
            batch.hash_table[s] = 0
            batch.hash_table[s, : ply + 1] = openings.hash_table[k, : ply + 1].to(dev)

    for s in range(rows):
        start_game(s)
    install_openings(list(range(rows)))

    chunks: list[dict[str, np.ndarray]] = []
    winners: dict[int, int] = {}
    truncated = 0
    active_sum = 0
    plies_run = 0
    ar_n1 = torch.arange(n + 1, device=dev)

    while True:
        with pt.phase("engine"):
            trunc = (batch.status == STATUS_PLAYING) & (batch.turn >= max_turns) & torch.from_numpy(
                slot_game >= 0
            ).to(dev)
            if bool(trunc.any()):
                win = area_winner(batch.board, batch.tables, batch.komi)
                batch.winner = torch.where(trunc, win, batch.winner)
                batch.status = torch.where(trunc, torch.full_like(batch.status, STATUS_ENDED), batch.status)
                truncated += int(trunc.sum())
            status = batch.status.cpu().numpy()
            winner = batch.winner.cpu().numpy()
            turn_now = batch.turn.cpu().numpy()
            done_slots = np.nonzero((status == STATUS_ENDED) & (slot_game >= 0))[0]
            fresh: list[int] = []
            for s in done_slots:
                g = int(slot_game[s])
                winners[g] = int(winner[s])
                total_plies[g] = int(turn_now[s]) - 1
                net_of[g] = int(net_plies[s])
                opening_of[g] = int(opening_ply[s])
                slot_game[s] = -1
                if refill and queue:
                    start_game(int(s))
                    fresh.append(int(s))
            if fresh:
                _reset_slots(batch, torch.tensor(fresh, dtype=torch.long, device=dev))
                install_openings(fresh)
            act_cpu = np.nonzero(slot_game >= 0)[0]
        if act_cpu.size == 0:
            break
        a = int(act_cpu.size)
        act = torch.from_numpy(act_cpu).to(dev)
        gids = slot_game[act_cpu]
        active_sum += a
        plies_run += 1

        # (1) and (2): encode the active games and evaluate the network once.
        with pt.phase("inference"):
            board_a = batch.board[act]
            to_move_a = batch.to_move[act]
            turn_a = batch.turn[act]
            bits, scalars = encode_packed_tensors(
                board_a, to_move_a, turn_a, batch.passes[act], size, life
            )
            x = expand_packed(bits, scalars, size).view(a, 9, size, size)
            logits, pass_logit, _ = net(x, with_value=False)
            full = torch.cat([logits.reshape(a, n), pass_logit.reshape(a, 1)], dim=1).double()
            if not bool(torch.isfinite(full).all()):
                raise RuntimeError("self-play: non-finite network output")

        with pt.phase("engine"):
            # (3): masks and temperature.
            temp = torch.where(
                torch.from_numpy(net_plies[act_cpu]).to(dev) < int(sp["tempMoves"]),
                torch.tensor(float(sp["tempEarly"]), dtype=torch.float64, device=dev),
                torch.tensor(float(sp["tempLate"]), dtype=torch.float64, device=dev),
            )
            pass_ok = turn_a.long() >= pass_min
            cand = torch.cat([board_a == 0, pass_ok.unsqueeze(1)], dim=1)
            scaled = (full / temp.clamp(min=MIN_TEMPERATURE).unsqueeze(1)).masked_fill(~cand, float("-inf"))
            mx = scaled.amax(dim=1, keepdim=True)
            mx = torch.where(torch.isinf(mx), torch.zeros_like(mx), mx)
            weights = torch.exp(scaled - mx)  # zero outside the candidate set

            # (4) and (5): sample, step, resample on rejection.
            chosen = torch.full((a,), -1, dtype=torch.long, device=dev)
            done = torch.zeros(a, dtype=torch.bool, device=dev)
            rejections = torch.zeros(a, dtype=torch.long, device=dev)
            exact = torch.zeros(a, dtype=torch.bool, device=dev)
            cand_now = cand.clone()
            mover = to_move_a.clone()
            while not bool(done.all()):
                rows_t = torch.nonzero(~done).squeeze(1)
                rows_cpu = rows_t.cpu().numpy()
                wr = weights[rows_t].masked_fill(~cand_now[rows_t], 0.0)
                total = wr.sum(dim=1)
                have = (total > 0).cpu().numpy()
                u = np.zeros(rows_cpu.size, dtype=np.float64)
                for i in np.nonzero(have)[0]:
                    u[i] = streams[int(gids[rows_cpu[i]])].next()
                r = torch.from_numpy(u).to(dev) * total
                cums = wr.cumsum(dim=1)
                k = (cums <= r.unsqueeze(1)).sum(dim=1)
                last = ((wr > 0).long() * ar_n1).amax(dim=1)
                k = torch.minimum(k, last)
                k = torch.where(torch.from_numpy(have).to(dev), k, torch.full_like(k, n))

                slots = act[rows_t]
                kind = torch.full((rows,), PLACE, dtype=torch.long, device=dev)
                point = torch.zeros((rows,), dtype=torch.long, device=dev)
                is_pass = k == n
                kind[slots] = torch.where(is_pass, torch.full_like(k, PASS), torch.full_like(k, PLACE))
                point[slots] = k.clamp(max=n - 1)
                active_full = torch.zeros(rows, dtype=torch.bool, device=dev)
                active_full[slots] = True
                res = apply_actions(batch, kind, point, active=active_full)
                ok = res.ok[slots]

                accepted = rows_t[ok]
                chosen[accepted] = k[ok]
                done[accepted] = True
                bad = rows_t[~ok]
                if bad.numel():
                    cand_now[bad, k[~ok]] = False
                    rejections[bad] += 1
                    need = bad[(rejections[bad] >= limit) & ~exact[bad]]
                    if need.numel():
                        legal = legal_mask_full(_select(batch, act[need]))
                        cand_now[need, :n] &= legal
                        exact[need] = True

        # (6): record the samples of this ply.
        with pt.phase("replay"):
            chunks.append(
                {
                    "game": gids.copy(),
                    "ply": (turn_a.long() - 1).cpu().numpy(),
                    "bits": bits.reshape(a, -1).cpu().numpy(),
                    "scalars": scalars.cpu().numpy(),
                    "action": chosen.cpu().numpy().astype(np.int16),
                    "temperature": temp.cpu().numpy().astype(np.float32),
                    "flags": np.where(pass_ok.cpu().numpy(), SAMPLE_FLAG_PASS_ALLOWED, 0).astype(np.uint8),
                    "mover": mover.cpu().numpy(),
                }
            )
        net_plies[act_cpu] += 1  # every active game played one network ply

    return {
        "chunks": chunks,
        "winners": winners,
        "total_plies": total_plies,
        "opening_plies": opening_of,
        "truncated": truncated,
        "active_sum": active_sum,
        "capacity_sum": plies_run * rows,
    }


# ---------------------------------------------------------------- entry point


def run(
    net: torch.nn.Module,
    cfg: dict[str, Any],
    seed: int,
    iteration: int,
    *,
    device: torch.device | str | None = None,
    mode: str = "refill",
    first_game: int = 0,
    num_games: int | None = None,
    phase_times: PhaseTimes | None = None,
    openings: Any = None,
    open_share: float = 0.0,
) -> SelfPlayResult:
    """Play games ``first_game .. first_game + num_games - 1`` and return their samples.

    ``num_games`` defaults to ``selfPlay.gamesPerIteration``. The network is used in ``eval()`` mode
    under ``torch.no_grad()`` and its previous mode is restored.

    ``openings`` is an ``OpeningStates`` cache and ``open_share`` the Opening_Share of this iteration. With
    ``open_share <= 0`` or ``openings=None`` the result equals a run without openings and the cache is not
    touched.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}, got {mode!r}")
    if not 0.0 <= float(open_share) <= 1.0:
        raise ValueError(f"open_share must be in [0, 1], got {open_share!r}")
    sp = cfg["selfPlay"]
    if openings is not None and open_share > 0:
        g = cfg["game"]
        if (
            openings.size != int(g["size"])
            or float(openings.komi) != float(g["komi"])
            or int(openings.life_activation_turn) != int(g["lifeActivationTurn"])
        ):
            raise ValueError("opening states were replayed for a different board size, komi or Life activation turn")
        if openings.count and int(openings.ply.max()) >= int(cfg["maxTurns"]):
            raise ValueError("opening positions reach maxTurns")
    count = int(sp["gamesPerIteration"]) if num_games is None else int(num_games)
    width = int(sp["gameBatchWidth"])
    dev = torch.device(device) if device is not None else next(net.parameters()).device
    pt = phase_times if phase_times is not None else PhaseTimes(dev)
    ids = list(range(first_game, first_game + count))
    groups = [ids] if mode == "refill" else [ids[i : i + width] for i in range(0, len(ids), width)]

    was_training = net.training
    net.eval()
    try:
        with torch.no_grad():
            parts = [_play(net, cfg, seed, iteration, g, width, mode == "refill", dev, pt, openings, float(open_share))
                for g in groups
                if g
            ]
    finally:
        net.train(was_training)

    size = int(cfg["game"]["size"])
    dtype = sample_dtype(size)
    chunks = [c for p in parts for c in p["chunks"]]
    winners = {g: w for p in parts for g, w in p["winners"].items()}
    total = {g: v for p in parts for g, v in p["total_plies"].items()}
    opening = {g: v for p in parts for g, v in p["opening_plies"].items()}
    result = SelfPlayResult(samples=np.zeros(0, dtype=dtype))
    if not chunks:
        return result

    cat = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
    order = np.lexsort((cat["ply"], cat["game"]))
    cat = {key: v[order] for key, v in cat.items()}
    win_codes = np.array([winners[int(g)] for g in cat["game"]], dtype=np.uint8)
    mover = cat["mover"]
    reward = np.where(win_codes == WINNER_DRAW, 0, np.where(win_codes == mover, 1, -1)).astype(np.int8)

    records = np.zeros(len(order), dtype=dtype)
    records["bits"] = cat["bits"]
    records["scalars"] = cat["scalars"]
    records["action"] = cat["action"]
    records["reward"] = reward
    records["temperature"] = cat["temperature"]
    records["flags"] = cat["flags"]

    game_ids = np.array(sorted(winners), dtype=np.int64)
    lengths = np.unique(cat["game"], return_counts=True)[1].astype(np.int64)
    codes = np.array([winners[int(g)] for g in game_ids], dtype=np.uint8)
    capacity = sum(p["capacity_sum"] for p in parts)
    result = SelfPlayResult(
        samples=records,
        games=len(game_ids),
        positions=len(records),
        black_wins=int((codes == WINNER_BLACK).sum()),
        white_wins=int((codes == WINNER_WHITE).sum()),
        draws=int((codes == WINNER_DRAW).sum()),
        truncated=sum(p["truncated"] for p in parts),
        occupancy=(sum(p["active_sum"] for p in parts) / capacity) if capacity else 0.0,
        game_ids=game_ids,
        game_lengths=lengths,
        game_winners=codes,
        game_total_plies=np.array([total[int(g)] for g in game_ids], dtype=np.int64),
        game_opening_plies=np.array([opening[int(g)] for g in game_ids], dtype=np.int64),
    )
    return result


__all__ = [
    "MODES",
    "OPENING_TAG",
    "SelfPlayResult",
    "Mulberry32",
    "choose_opening",
    "derive_seed",
    "run",
    "sample_dtype",
]
