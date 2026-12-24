"""Lookahead self-play and TD(lambda) targets (Requirement 26, design section 11, task 26.11).

``run`` plays games with the one-ply lookahead chooser on the Python_Engine. At every ply it builds the
Candidate_Set of every active game (``candidate_sets``, plus pass), applies all candidates once
(``afterstates``, the Afterstate_Batch), encodes the legal non-terminal afterstates, evaluates the
Afterstate_Value_Network once for all of them and scores each candidate:

- a non-terminal candidate scores ``-v`` where ``v`` is the network value for the player to move in the
  afterstate (non-finite scores are excluded);
- a terminal candidate scores ``+1`` (win), ``0`` (draw) or ``-1`` (loss) from the mover's viewpoint;
- a winning terminal candidate is always played (uniform among the winning ones); a losing terminal
  candidate is excluded unless every candidate loses;
- pass is a candidate when ``turn >= passMinTurn`` or no placement is legal. If nothing is eligible the
  game passes.

The move is sampled from ``softmax(score / tau)`` over the eligible candidates, with ``tau`` falling
linearly over the iterations (:func:`temperature`). Game ``g`` draws from its own ``Mulberry32`` stream
seeded ``derive_seed(seed, iteration, g)``, exactly one draw per network ply, so the moves of a game depend
on the seed, the iteration, the game index and the network only, not on the other games of the
Game_Batch (Requirement 26.7). Openings are chosen as in ``batched_selfplay`` (seeded ``choose_opening``,
cached Opening_Positions, no records for opening plies). A game that reaches ``maxTurns`` is scored with
the area score.

Records (Requirement 26.8), per network ply: the packed ``enc-v1`` encoding of the chosen afterstate
(relative to the player to move in it), the mover, and the value the network gave the chosen afterstate at
play time (for a terminal afterstate the exact value ``-result of the mover``; for the pass fallback
without an evaluated afterstate ``0``). At game end :func:`td_lambda_targets` turns them into targets
(Requirement 26.9). Phase_Times: ``engine`` (candidates, ``applyAction``, encoding, scoring, sampling,
move application) and ``inference`` (the forward pass) are separate; recording is charged to ``replay``.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from afterstate import NO_CANDIDATE, afterstates, candidate_sets, encode_afterstates, with_pass
from batched_selfplay import MODES, Mulberry32, _reset_slots, choose_opening, derive_seed
from phase_times import PhaseTimes
from pyengine.board import STATUS_ENDED, STATUS_PLAYING, GameBatch
from pyengine.legal import _select
from pyengine.rules import PASS, PLACE, apply_actions
from pyengine.score import WINNER_BLACK, WINNER_DRAW, WINNER_WHITE, area_winner

MIN_TEMPERATURE = 1e-3


# ---------------------------------------------------------------- schedule and targets


def temperature(la: dict[str, Any], iteration: int) -> float:
    """Linear decay from ``temperatureStart`` to ``temperatureEnd`` over ``temperatureDecayIterations``."""
    frac = min(max(iteration, 0) / float(la["temperatureDecayIterations"]), 1.0)
    return float(la["temperatureStart"]) + (float(la["temperatureEnd"]) - float(la["temperatureStart"])) * frac


def td_lambda_targets(values: np.ndarray, outcome: float, lam: float) -> np.ndarray:
    """TD(lambda) targets of one game, discount 1, clipped to [-1, 1].

    ``values[t]`` is the value the network gave the chosen afterstate ``a_t`` (for the player to move in
    ``a_t``, the opponent of the mover at ``t``). ``outcome`` is the result of the mover at the last ply
    (+1, 0, -1). With ``G_T = outcome`` and ``G_t = (1 - lam) * values[t+1] + lam * (-G_{t+1})`` (the
    mover's lambda-return), the target of ``a_t`` is ``-G_t``.
    """
    t = len(values)
    out = np.zeros(t, dtype=np.float64)
    if t == 0:
        return out.astype(np.float32)
    g = float(outcome)
    out[t - 1] = -g
    for i in range(t - 2, -1, -1):
        g = (1.0 - lam) * float(values[i + 1]) + lam * (-g)
        out[i] = -g
    return np.clip(out, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- result


@dataclass
class LookaheadResult:
    """Records ordered by game index then ply. All arrays have one row per recorded network ply."""

    game: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    ply: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))  # engine turn - 1 before the move
    bits: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.uint8))
    scalars: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    mover: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))  # 1 black, 2 white
    value: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))  # played value
    target: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    candidates: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))  # eligible per ply
    games: int = 0
    black_wins: int = 0
    white_wins: int = 0
    draws: int = 0
    truncated: int = 0
    occupancy: float = 0.0
    game_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    game_lengths: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))  # network plies
    game_winners: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    game_total_plies: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    game_opening_plies: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def positions(self) -> int:
        return int(self.game.shape[0])

    @property
    def opening_games(self) -> int:
        return int((self.game_opening_plies > 0).sum())

    def stats(self) -> dict[str, Any]:
        """Per-iteration statistics for the log (Requirement 26.15)."""
        return {
            "games": self.games,
            "positions": self.positions,
            "openingGames": self.opening_games,
            "meanChosenValue": float(self.value.mean()) if self.positions else 0.0,
            "candidateCount": float(self.candidates.mean()) if self.positions else 0.0,
            "meanGameLength": float(self.game_total_plies.mean()) if self.games else 0.0,
            "meanNetworkPlies": float(self.game_lengths.mean()) if self.games else 0.0,
            "blackWins": self.black_wins,
            "whiteWins": self.white_wins,
            "draws": self.draws,
            "whiteWinShare": (self.white_wins / self.games) if self.games else 0.0,
            "truncatedGames": self.truncated,
            "batchOccupancy": self.occupancy,
        }


# ---------------------------------------------------------------- one run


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
    openings: Any,
    open_share: float,
) -> dict[str, Any]:
    game = cfg["game"]
    la = cfg["lookahead"]
    size = int(game["size"])
    n = size * size
    max_turns = int(cfg["maxTurns"])
    pass_min = int(cfg["passMinTurn"])
    radius = int(la["searchRadius"])
    k_cap = int(la["maxCandidates"])
    tau = max(temperature(la, iteration), MIN_TEMPERATURE)

    rows = min(width, len(game_ids))
    batch = GameBatch.new(
        rows, size, device=dev, komi=float(game["komi"]),
        life_activation_turn=int(game["lifeActivationTurn"]), max_turns=max_turns,
    )
    queue = deque(game_ids)
    slot_game = np.full(rows, -1, dtype=np.int64)
    streams: dict[int, Mulberry32] = {}
    use_openings = openings is not None and open_share > 0 and openings.count > 0
    net_plies = np.zeros(rows, dtype=np.int64)
    opening_ply = np.zeros(rows, dtype=np.int64)
    slot_open = np.full(rows, -1, dtype=np.int64)
    winners: dict[int, int] = {}
    total_plies: dict[int, int] = {}
    opening_of: dict[int, int] = {}

    def start_game(slot: int) -> None:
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
    truncated = 0
    active_sum = 0
    plies_run = 0
    ar_cols = torch.arange(k_cap + 1, device=dev)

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
            fresh: list[int] = []
            for s in np.nonzero((status == STATUS_ENDED) & (slot_game >= 0))[0]:
                g = int(slot_game[s])
                winners[g] = int(winner[s])
                total_plies[g] = int(turn_now[s]) - 1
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

        with pt.phase("engine"):
            sub = _select(batch, act)
            cands = with_pass(candidate_sets(sub, radius, k_cap), n)  # [a, K+1]
            after = afterstates(sub, cands)
            is_pass = cands == n
            real = cands != NO_CANDIDATE
            place_legal = (after.legal & ~is_pass).any(dim=1)
            pass_ok = (sub.turn.long() >= pass_min) | ~place_legal
            usable = after.legal & ~(is_pass & ~pass_ok.unsqueeze(1))
            need_eval = (usable & ~after.terminal).reshape(-1)
            x = encode_afterstates(after, need_eval)
        with pt.phase("inference"):
            v = net(x).double() if x.shape[0] else torch.zeros(0, dtype=torch.float64, device=dev)
        with pt.phase("engine"):
            width_c = cands.shape[1]
            vals = torch.zeros(a * width_c, dtype=torch.float64, device=dev)
            vals[need_eval.nonzero(as_tuple=True)[0]] = v
            term_val = -after.mover_result.reshape(-1).double()
            vals = torch.where(after.terminal.reshape(-1), term_val, vals).view(a, width_c)
            score = torch.where(after.terminal, after.mover_result.double(), -vals)
            finite = usable & torch.isfinite(score)
            win_t = finite & after.terminal & (after.mover_result > 0)
            loss_t = finite & after.terminal & (after.mover_result < 0)
            has_win = win_t.any(dim=1, keepdim=True)
            has_nonloss = (finite & ~loss_t).any(dim=1, keepdim=True)
            eligible = torch.where(has_win, win_t, torch.where(has_nonloss, finite & ~loss_t, finite))
            scaled = torch.where(has_win, torch.zeros_like(score), score / tau).masked_fill(~eligible, float("-inf"))
            mx = scaled.amax(dim=1, keepdim=True)
            mx = torch.where(torch.isinf(mx), torch.zeros_like(mx), mx)
            weights = torch.exp(scaled - mx)  # zero outside the eligible set
            total = weights.sum(dim=1)
            have = total > 0
            u = torch.from_numpy(
                np.array([streams[int(g)].next() for g in gids], dtype=np.float64)
            ).to(dev)  # exactly one draw per game and ply
            r = u * total
            pick = (weights.cumsum(dim=1) <= r.unsqueeze(1)).sum(dim=1)
            last = ((weights > 0).long() * (ar_cols + 1)).amax(dim=1) - 1
            pick = torch.minimum(pick, last.clamp(min=0))
            pass_col = torch.argmax((cands == n).long(), dim=1)  # the pass column (always present)
            pick = torch.where(have, pick, pass_col)
            rowi = torch.arange(a, device=dev)
            chosen = cands[rowi, pick]
            flat = rowi * width_c + pick
            played = torch.where(have, vals[rowi, pick], torch.zeros(a, dtype=torch.float64, device=dev))
            counts = eligible.sum(dim=1)
            bits, scalars = encode_afterstates(after, flat, packed=True)
            mover = sub.to_move.clone()
            turn_a = sub.turn.long().clone()

            kind_a = torch.where(chosen == n, torch.full_like(chosen, PASS), torch.full_like(chosen, PLACE))
            point_a = torch.where(chosen == n, torch.zeros_like(chosen), chosen)
            kind = torch.full((rows,), PLACE, dtype=torch.long, device=dev)
            point = torch.zeros((rows,), dtype=torch.long, device=dev)
            kind[act] = kind_a
            point[act] = point_a
            active_full = torch.zeros(rows, dtype=torch.bool, device=dev)
            active_full[act] = True
            res = apply_actions(batch, kind, point, active=active_full)
            if not bool(res.ok[act].all()):
                raise RuntimeError("lookahead self-play: the engine rejected a chosen candidate")

        with pt.phase("replay"):
            chunks.append(
                {
                    "game": gids.copy(),
                    "ply": (turn_a - 1).cpu().numpy(),
                    "bits": bits.reshape(a, -1).cpu().numpy(),
                    "scalars": scalars.cpu().numpy().astype(np.float32),
                    "mover": mover.cpu().numpy(),
                    "value": played.cpu().numpy().astype(np.float32),
                    "candidates": counts.cpu().numpy().astype(np.int32),
                }
            )
        net_plies[act_cpu] += 1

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
    width: int | None = None,
    phase_times: PhaseTimes | None = None,
    openings: Any = None,
    open_share: float = 0.0,
) -> LookaheadResult:
    """Play games ``first_game .. first_game + num_games - 1`` and return records with TD(lambda) targets.

    ``num_games`` defaults to ``lookahead.gamesPerIteration`` and ``width`` to ``selfPlay.gameBatchWidth``.
    The network runs in ``eval()`` mode under ``torch.no_grad()`` and its previous mode is restored.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}, got {mode!r}")
    if not 0.0 <= float(open_share) <= 1.0:
        raise ValueError(f"open_share must be in [0, 1], got {open_share!r}")
    g = cfg["game"]
    if openings is not None and open_share > 0:
        if (
            openings.size != int(g["size"])
            or float(openings.komi) != float(g["komi"])
            or int(openings.life_activation_turn) != int(g["lifeActivationTurn"])
        ):
            raise ValueError("opening states were replayed for a different board size, komi or Life activation turn")
        if openings.count and int(openings.ply.max()) >= int(cfg["maxTurns"]):
            raise ValueError("opening positions reach maxTurns")
    la = cfg["lookahead"]
    count = int(la["gamesPerIteration"]) if num_games is None else int(num_games)
    w = int(cfg["selfPlay"]["gameBatchWidth"]) if width is None else int(width)
    dev = torch.device(device) if device is not None else next(net.parameters()).device
    pt = phase_times if phase_times is not None else PhaseTimes(dev)
    ids = list(range(first_game, first_game + count))
    groups = [ids] if mode == "refill" else [ids[i : i + w] for i in range(0, len(ids), w)]

    was_training = net.training
    net.eval()
    try:
        with torch.no_grad():
            parts = [
                _play(net, cfg, seed, iteration, grp, w, mode == "refill", dev, pt, openings, float(open_share))
                for grp in groups
                if grp
            ]
    finally:
        net.train(was_training)

    chunks = [c for p in parts for c in p["chunks"]]
    if not chunks:
        return LookaheadResult()
    winners = {gm: wn for p in parts for gm, wn in p["winners"].items()}
    total = {gm: v for p in parts for gm, v in p["total_plies"].items()}
    opening = {gm: v for p in parts for gm, v in p["opening_plies"].items()}

    cat = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
    order = np.lexsort((cat["ply"], cat["game"]))
    cat = {key: val[order] for key, val in cat.items()}
    game_ids, starts, lengths = np.unique(cat["game"], return_index=True, return_counts=True)
    lam = float(la["lambda"])
    target = np.zeros(len(order), dtype=np.float32)
    codes = np.array([winners[int(gm)] for gm in game_ids], dtype=np.uint8)
    for gm, start, length, code in zip(game_ids, starts, lengths, codes):
        sl = slice(int(start), int(start) + int(length))
        last_mover = int(cat["mover"][sl][-1])
        if code == WINNER_DRAW:
            z = 0.0
        else:
            z = 1.0 if int(code) == last_mover else -1.0  # winner codes equal the side codes (1 black, 2 white)
        target[sl] = td_lambda_targets(cat["value"][sl], z, lam)

    capacity = sum(p["capacity_sum"] for p in parts)
    return LookaheadResult(
        game=cat["game"].astype(np.int64),
        ply=cat["ply"].astype(np.int64),
        bits=cat["bits"],
        scalars=cat["scalars"],
        mover=cat["mover"].astype(np.uint8),
        value=cat["value"],
        target=target,
        candidates=cat["candidates"],
        games=len(game_ids),
        black_wins=int((codes == WINNER_BLACK).sum()),
        white_wins=int((codes == WINNER_WHITE).sum()),
        draws=int((codes == WINNER_DRAW).sum()),
        truncated=sum(p["truncated"] for p in parts),
        occupancy=(sum(p["active_sum"] for p in parts) / capacity) if capacity else 0.0,
        game_ids=game_ids.astype(np.int64),
        game_lengths=lengths.astype(np.int64),
        game_winners=codes,
        game_total_plies=np.array([total[int(gm)] for gm in game_ids], dtype=np.int64),
        game_opening_plies=np.array([opening[int(gm)] for gm in game_ids], dtype=np.int64),
    )


__all__ = ["LookaheadResult", "run", "td_lambda_targets", "temperature"]
