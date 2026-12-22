"""Single-game reference port of the TypeScript Engine, in plain Python.

Line-by-line port of ``board.ts``, ``go.ts``, ``life.ts``, ``score.ts``,
``repetition.ts`` (positional superko) and ``turn.ts``. It is deliberately slow and
simple: it is the oracle the batched tensor engine is checked against.

Board: flat list of ints, length ``size * size``. 0 empty, 1 black, 2 white.
Actions: ``{"type": "place", "point": p}``, ``{"type": "pass"}``, ``{"type": "resign"}``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

BOARD_SIZES = (9, 13, 19)

_TABLES: dict[int, tuple[list[list[int]], list[list[int]]]] = {}


def neighbor_tables(size: int) -> tuple[list[list[int]], list[list[int]]]:
    """Return ``(orthogonal, moore)`` neighbor lists per point (no wrap-around)."""
    if size not in BOARD_SIZES:
        raise ValueError(f"Unsupported board size: {size}")
    cached = _TABLES.get(size)
    if cached is not None:
        return cached
    orthogonal: list[list[int]] = []
    moore: list[list[int]] = []
    for y in range(size):
        for x in range(size):
            o: list[int] = []
            m: list[int] = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx = x + dx
                    ny = y + dy
                    if nx < 0 or ny < 0 or nx >= size or ny >= size:
                        continue
                    p = ny * size + nx
                    m.append(p)
                    if dx == 0 or dy == 0:
                        o.append(p)
            orthogonal.append(o)
            moore.append(m)
    _TABLES[size] = (orthogonal, moore)
    return _TABLES[size]


def opponent_of(team: str) -> str:
    return "white" if team == "black" else "black"


def team_cell(team: str) -> int:
    return 1 if team == "black" else 2


def position_key(board: list[int], to_move: str) -> str:
    return ("b:" if to_move == "black" else "w:") + "".join(str(c) for c in board)


@dataclass
class Config:
    size: int = 19
    komi: float = 6.5
    lifeActivationTurn: int = 15
    repetitionRule: str = "positional-superko"
    borderRuleGraceTurns: int = 20

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Config":
        known = Config.__dataclass_fields__.keys()
        return Config(**{k: v for k, v in d.items() if k in known})


@dataclass
class State:
    config: Config
    board: list[int]
    to_move: str = "black"
    turn_number: int = 1
    consecutive_passes: int = 0
    status: str = "playing"
    result: Optional[dict[str, Any]] = None
    position_keys: set[str] = field(default_factory=set)


def new_game(config: Optional[dict[str, Any]] = None) -> State:
    cfg = Config.from_dict(config or {})
    board = [0] * (cfg.size * cfg.size)
    neighbor_tables(cfg.size)
    return State(config=cfg, board=board, position_keys={position_key(board, "black")})


def state_from_dict(d: dict[str, Any]) -> State:
    """Build a state from a golden ``cases.json`` case or a game ``initial`` record."""
    cfg = Config.from_dict(d["config"]) if "config" in d else Config()
    board = [int(ch) for ch in d["board"]]
    to_move = d["toMove"]
    keys = d.get("positionKeys")
    keys_set = set(keys) if keys is not None else {position_key(board, to_move)}
    return State(
        config=cfg,
        board=board,
        to_move=to_move,
        turn_number=d["turnNumber"],
        consecutive_passes=d["consecutivePasses"],
        status=d.get("status", "playing"),
        position_keys=keys_set,
    )


# ---------------------------------------------------------------- groups (board.ts)


def find_group(board: list[int], start: int, size: int) -> Optional[dict[str, Any]]:
    team = board[start]
    if team == 0:
        return None
    nb = neighbor_tables(size)[0]
    seen = [False] * len(board)
    lib_seen = [False] * len(board)
    stones = [start]
    liberties: list[int] = []
    seen[start] = True
    i = 0
    while i < len(stones):
        for n in nb[stones[i]]:
            c = board[n]
            if c == 0:
                if not lib_seen[n]:
                    lib_seen[n] = True
                    liberties.append(n)
            elif c == team and not seen[n]:
                seen[n] = True
                stones.append(n)
        i += 1
    return {"team": team, "stones": stones, "liberties": liberties}


def find_all_groups(board: list[int], size: int) -> list[dict[str, Any]]:
    nb = neighbor_tables(size)[0]
    assigned = [False] * len(board)
    lib_mark = [-1] * len(board)
    groups: list[dict[str, Any]] = []
    for p in range(len(board)):
        team = board[p]
        if team == 0 or assigned[p]:
            continue
        stones = [p]
        liberties: list[int] = []
        gid = len(groups)
        assigned[p] = True
        i = 0
        while i < len(stones):
            for n in nb[stones[i]]:
                c = board[n]
                if c == 0:
                    if lib_mark[n] != gid:
                        lib_mark[n] = gid
                        liberties.append(n)
                elif c == team and not assigned[n]:
                    assigned[n] = True
                    stones.append(n)
            i += 1
        groups.append({"team": team, "stones": stones, "liberties": liberties})
    return groups


# ---------------------------------------------------------------- captures (go.ts)


def capture_zero_liberty(board: list[int], team: str, size: int) -> list[int]:
    """Remove every zero-liberty group of ``team``. Mutates ``board``."""
    cell = team_cell(team)
    removed: list[int] = []
    for g in find_all_groups(board, size):
        if g["team"] == cell and len(g["liberties"]) == 0:
            for p in g["stones"]:
                board[p] = 0
                removed.append(p)
    return removed


def capture_adjacent_enemies(board: list[int], placed: int, team: str, size: int) -> list[int]:
    """Remove zero-liberty enemy groups orthogonally adjacent to ``placed``. Mutates ``board``."""
    nb = neighbor_tables(size)[0]
    enemy = team_cell(opponent_of(team))
    removed: list[int] = []
    for n in nb[placed]:
        if board[n] != enemy:
            continue
        g = find_group(board, n, size)
        if g is not None and len(g["liberties"]) == 0:
            for p in g["stones"]:
                board[p] = 0
                removed.append(p)
    return removed


# ---------------------------------------------------------------- life (life.ts)


def life_generation(board: list[int], size: int) -> list[int]:
    moore = neighbor_tables(size)[1]
    nxt = [0] * len(board)
    for p in range(len(board)):
        black = 0
        white = 0
        for n in moore[p]:
            c = board[n]
            if c == 1:
                black += 1
            elif c == 2:
                white += 1
        cell = board[p]
        if cell == 0:
            if black == 3 and white != 3:
                nxt[p] = 1
            elif white == 3 and black != 3:
                nxt[p] = 2
        else:
            friendly = black if cell == 1 else white
            if friendly in (2, 3) and black + white <= 3:
                nxt[p] = cell
    return nxt


# ---------------------------------------------------------------- score (score.ts)


def score_area(board: list[int], config: Config) -> dict[str, Any]:
    size = config.size
    nb = neighbor_tables(size)[0]
    seen = [False] * len(board)
    stones = [0, 0, 0]
    area = [0, 0, 0]
    for p in range(len(board)):
        c = board[p]
        if c != 0:
            stones[c] += 1
            continue
        if seen[p]:
            continue
        region = [p]
        seen[p] = True
        borders = 0
        i = 0
        while i < len(region):
            for n in nb[region[i]]:
                v = board[n]
                if v == 0:
                    if not seen[n]:
                        seen[n] = True
                        region.append(n)
                else:
                    borders |= v
            i += 1
        if borders in (1, 2):
            area[borders] += len(region)

    def make(c: int) -> dict[str, Any]:
        komi = config.komi if c == 2 else 0
        return {
            "stones": stones[c],
            "area": area[c],
            "komi": komi,
            "total": stones[c] + area[c] + komi,
        }

    black = make(1)
    white = make(2)
    if black["total"] > white["total"]:
        winner = "black"
    elif white["total"] > black["total"]:
        winner = "white"
    else:
        winner = "draw"
    return {"black": black, "white": white, "winner": winner}


# ---------------------------------------------------------------- turn (turn.ts)


def life_and_capture(board: list[int], turn_number: int, config: Config, to_move: str) -> dict[str, Any]:
    died: list[int] = []
    born: list[int] = []
    b = board
    if turn_number >= config.lifeActivationTurn:
        nxt = life_generation(b, config.size)
        for p in range(len(b)):
            if b[p] != 0 and nxt[p] == 0:
                died.append(p)
            elif b[p] == 0 and nxt[p] != 0:
                born.append(p)
        b = nxt
    removed_after_life = capture_zero_liberty(b, opponent_of(to_move), config.size)
    removed_after_life += capture_zero_liberty(b, to_move, config.size)
    return {"board": b, "died": died, "born": born, "removedByGoAfterLife": removed_after_life}


def apply_action(state: State, action: dict[str, Any]) -> dict[str, Any]:
    """Full turn resolution. Never mutates ``state``.

    Returns ``{"ok": False, "reason": ...}`` or ``{"ok": True, "state": State, "trace": {...}}``.
    """
    if state.status != "playing":
        return {"ok": False, "reason": "game-over"}

    team = state.to_move
    other = opponent_of(team)
    cfg = state.config
    size = cfg.size

    if action["type"] == "resign":
        result = {"winner": other, "reason": "resign"}
        key = position_key(state.board, team)
        new_state = State(
            config=cfg,
            board=list(state.board),
            to_move=state.to_move,
            turn_number=state.turn_number,
            consecutive_passes=state.consecutive_passes,
            status="ended",
            result=result,
            position_keys=set(state.position_keys),
        )
        del key  # history is not tracked by the reference
        return {
            "ok": True,
            "state": new_state,
            "trace": {"removedByGo": [], "died": [], "born": [], "removedByGoAfterLife": []},
        }

    board = list(state.board)
    removed_by_go: list[int] = []

    if action["type"] == "place":
        p = action.get("point")
        if not isinstance(p, int) or isinstance(p, bool) or p < 0 or p >= len(board):
            return {"ok": False, "reason": "out-of-bounds"}
        if board[p] != 0:
            return {"ok": False, "reason": "occupied"}
        nb = neighbor_tables(size)[0]
        board[p] = team_cell(team)
        # Step 2
        removed_by_go = capture_adjacent_enemies(board, p, team, size)
        # Suicide check: the placed stone's group needs a liberty.
        mine = team_cell(team)
        seen = {p}
        stack = [p]
        has_liberty = False
        while stack and not has_liberty:
            q = stack.pop()
            for n in nb[q]:
                v = board[n]
                if v == 0:
                    has_liberty = True
                    break
                if v == mine and n not in seen:
                    seen.add(n)
                    stack.append(n)
        if not has_liberty:
            return {"ok": False, "reason": "suicide"}
    elif action["type"] == "pass":
        pass
    else:
        return {"ok": False, "reason": "out-of-bounds"}

    # Steps 3 and 4
    life = life_and_capture(board, state.turn_number, cfg, state.to_move)
    board = life["board"]

    next_player = other
    key = position_key(board, next_player)

    if action["type"] == "place":
        # positional superko (the only implemented rule)
        if key in state.position_keys:
            return {"ok": False, "reason": "repetition"}

    consecutive_passes = state.consecutive_passes + 1 if action["type"] == "pass" else 0
    position_keys = set(state.position_keys)
    position_keys.add(key)

    nxt = State(
        config=cfg,
        board=board,
        to_move=next_player,
        turn_number=state.turn_number + 1,
        consecutive_passes=consecutive_passes,
        status="playing",
        position_keys=position_keys,
    )
    if consecutive_passes >= 2:
        s = score_area(nxt.board, cfg)
        nxt.status = "ended"
        nxt.result = {
            "winner": s["winner"],
            "reason": "passes",
            "scores": {"black": s["black"], "white": s["white"]},
        }

    trace = {
        "removedByGo": removed_by_go,
        "died": life["died"],
        "born": life["born"],
        "removedByGoAfterLife": life["removedByGoAfterLife"],
    }
    return {"ok": True, "state": nxt, "trace": trace}


def legal_moves(state: State) -> list[int]:
    """All points where a ``place`` action would be accepted."""
    if state.status != "playing":
        return []
    moves: list[int] = []
    for p in range(len(state.board)):
        if state.board[p] != 0:
            continue
        if apply_action(state, {"type": "place", "point": p})["ok"]:
            moves.append(p)
    return moves
