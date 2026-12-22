# Design Document: Go-Life

## Overview

Go-Life is a two-player browser game that combines Go with Conway's Game of Life. Each turn has a Placement (or Pass), Go captures, one Life generation (from the Life activation turn onward), and a second Go capture pass. The winner is decided by area scoring with komi. Three modes are supported: local two-player, single-player against a computer, and online play with a room code.

The design is organized around one decision: **all rules live in a pure, framework-free TypeScript module (`engine`)** that the browser client, the computer opponent, and the online server import. The engine has no browser or Node.js dependency (Requirement 15.7, 12.9). Everything else (renderer, UI, worker, server) is a thin shell around it.

### Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Engine style | Pure functions over immutable state; `applyAction(state, action) -> Result` | Determinism (15.1), easy undo/replay (9.6, 14.5), safe sharing between client and server, ideal for property tests |
| Board representation | Flat `Uint8Array` of length `size*size` (0 empty, 1 black, 2 white) with precomputed neighbor tables per size | Fast Life and flood-fill, cheap copy for Monte Carlo playouts, trivial to serialize |
| Repetition rule | Pluggable `RepetitionRule` interface; default `PositionalSuperko` | Requirement 7.5 asks for a replaceable module |
| Position key for superko | Board contents plus player to move, hashed to a string key (Zobrist 64-bit as `bigint`, with the full board string as the stored key to avoid collision risk) | Matches the glossary definition of Position. A plain string key of the board plus player is collision-free and fast enough for at most 361 points, so the design uses that string directly |
| Server transport | `ws` WebSocket library on Node.js, JSON messages validated with `zod` | Requirement 12.15 requires format and size validation. `zod` gives one schema per message type shared by client and server |
| Computer opponent | Flat Monte Carlo with time budget, run in a Web Worker | Requirement 11.3 asks for low effort and reasonable strength. Worker keeps the UI responsive (11.7) |
| Rendering | HTML Canvas with a small scene layer and `requestAnimationFrame` loop | Erase_Animation is a per-stone clip animation, which is straightforward on Canvas |
| Persistence | `localStorage` for local and single-player games (10.5) | Uses the engine Serializer |

### Research Summary

- **Ko and superko.** Positional superko forbids recreating any earlier whole-board position and is used in several rulesets (for example Chinese-style and AGA-style area rules use situational or positional superko). Life generations make repeated positions more likely in patterns like blinkers, so superko is applied to the position after full Turn_Resolution, as Requirement 7.4 states.
- **Life with teams.** Team-specific births are a "colored Life" variant (compare Immigration and QuadLife). The rules in Requirement 4 are a custom variant: birth and survival count friendly stones, and overcrowding counts all stones. Because the rules are fully specified, no external reference is needed beyond treating them as the source of truth.
- **Area scoring.** Area scoring counts stones plus surrounded empty regions. With no dead-stone phase (8.7), a region is owned only when all bordering stones are one color, which is the standard flood-fill algorithm.
- **Monte Carlo search.** Flat Monte Carlo (random playouts per candidate move, choose the best win rate) is a well-known low-effort baseline for Go engines and is sufficient for a single strength level (11.3, 11.5).
- **Web Worker.** Browsers run workers on a separate thread, which satisfies 11.7 without changing engine code, since the engine has no DOM dependency.

*Content was rephrased for compliance with licensing restrictions.*

## Architecture

```mermaid
graph TD
    subgraph Shared["packages/engine (pure TS, no DOM, no Node APIs)"]
        Types[types.ts]
        Board[board.ts: neighbors, groups, liberties]
        Go[go.ts: captures, legality]
        Life[life.ts: generation]
        Turn[turn.ts: resolveTurn, applyAction]
        Rep[repetition.ts: RepetitionRule, PositionalSuperko]
        Score[score.ts: area scoring]
        Ser[serializer.ts: JSON in and out]
        Cfg[config.ts: validate Game_Config]
        Proto[protocol.ts: message schemas]
    end

    subgraph Client["packages/client (Vite)"]
        UI[UI: menus, controls, rules panel]
        Ctl[GameController]
        Rend[Renderer: Canvas + animations]
        Store[LocalStore: localStorage]
        Net[NetClient: WebSocket]
        Worker[AI Worker: Computer_Player]
    end

    subgraph Server["packages/server (Node.js)"]
        WS[WebSocket endpoint]
        RM[RoomManager]
        Room[Room: authoritative state]
    end

    Ctl --> Turn
    Ctl --> Rend
    Ctl --> Store
    Ctl --> Net
    Ctl --> Worker
    UI --> Ctl
    Worker --> Turn
    Net <--> WS
    WS --> RM --> Room --> Turn
    Turn --> Go
    Turn --> Life
    Turn --> Rep
    Turn --> Score
    Store --> Ser
    Room --> Ser
```

### Package Layout

A npm workspace with three packages: `engine`, `client`, `server`. `client` and `server` depend on `engine`; `engine` depends on nothing at runtime. Tests use Vitest and fast-check (Requirement 16.6).

### Turn Resolution Flow

```mermaid
sequenceDiagram
    participant C as Caller
    participant T as applyAction
    participant G as Go module
    participant L as Life module
    participant R as RepetitionRule

    C->>T: state, action (place or pass or resign)
    T->>T: validate (game not over, point empty)
    T->>G: place stone, capture enemy groups with 0 liberties (step 2)
    T->>G: reject if own group has 0 liberties (suicide)
    alt turnNumber >= lifeActivationTurn
        T->>L: one Life generation (step 3)
    end
    T->>G: capture 0-liberty groups, opponent first then active (step 4)
    T->>R: is resulting Position a repeat? (placements only)
    R-->>T: ok or reject
    T->>T: switch player, append history, turnNumber + 1
    T-->>C: Result with new state and a TurnTrace
```

The `TurnTrace` records the board after step 2 and after step 4, and the lists of removed and born points per step. The renderer uses it for Erase_Animation, instant births, and the one-step preview (Requirement 5.6, 9.10 to 9.13).

## Components and Interfaces

### Engine Types

```ts
type Team = 'black' | 'white';
type Cell = 0 | 1 | 2;               // empty, black, white
type Point = number;                  // index = y * size + x

interface GameConfig {
  size: 9 | 13 | 19;                  // default 19
  komi: number;                       // default 6.5
  lifeActivationTurn: number;         // integer 1..50, default 15
  borderRuleGraceTurns: number;       // integer 0..100, default 20
  repetitionRule: 'positional-superko' | 'border'; // default superko
}

type Action =
  | { type: 'place'; point: Point }
  | { type: 'pass' }
  | { type: 'resign' };

type RejectReason =
  | 'game-over' | 'out-of-bounds' | 'occupied' | 'suicide' | 'repetition';

type Result =
  | { ok: true; state: GameState; trace: TurnTrace }
  | { ok: false; reason: RejectReason };
```

### Engine Functions

| Function | Responsibility | Requirements |
|---|---|---|
| `newGame(config?)` | Empty board, Black to move, turn 1 | 1.2, 1.3, 1.5 |
| `validateConfig(partial)` | Range checks, returns a valid config or a list of errors | 1.1, 13.3, 13.4 |
| `applyAction(state, action)` | Full Turn_Resolution. Returns `Result`. Never mutates input | 2, 3, 5, 6, 7 |
| `legalMoves(state)` | All points where `place` would be accepted | 6.4, 11.6 |
| `lifeGeneration(board)` | Pure simultaneous Life update | 4 |
| `captureZeroLiberty(board, order)` | Remove zero-liberty groups | 3 |
| `scoreArea(state)` | Stones, owned empty regions, komi, winner | 8 |
| `undo(history)` | Restore earlier snapshot | 9.6 |
| `serialize(state)` / `parse(text)` | JSON round trip | 14 |

`applyAction` is the only function that advances state. It is deterministic: it uses no clock and no random source (Requirement 15.1).

### Turn_Resolution Algorithm (applyAction for `place`)

1. If `state.status !== 'playing'`, reject `game-over`.
2. If the point is out of range, reject `out-of-bounds`. If the point holds a stone, reject `occupied`.
3. Copy the board. Set the point to the active team.
4. **Step 2.** Find enemy groups adjacent to the placed stone with zero liberties and remove them. Only enemy groups touching the new stone can lose their last liberty, so only those need checking. Record `removedByGo`.
5. If the placed stone's group has zero liberties, reject `suicide`.
6. Snapshot `afterStep2`.
7. **Step 3.** If `turnNumber >= lifeActivationTurn`, run `lifeGeneration`. Record `died` and `born`.
8. **Step 4.** Remove all zero-liberty groups of the opponent, then all zero-liberty groups of the active team. Record `removedByGoAfterLife`. Snapshot `afterStep4`.
9. Ask the active `RepetitionRule` whether the resulting Position (board and next player) already occurred. If yes, reject `repetition`.
10. Switch player, increment `turnNumber`, append the position key and move to history, reset the consecutive-pass counter.

For `pass`: skip steps 2 to 6 (and step 9, since a pass cannot be rejected), run steps 7, 8, and 10. The pass counter increments. When it reaches 2, the status becomes `ended` and `scoreArea` runs. For `resign`: status becomes `ended` with the other team as winner and the reason `resign`.

If the active player has no legal placement, the controller (and the server) submits a `pass` on that player's behalf (Requirement 6.4). The engine exposes `legalMoves(state).length === 0` for this check.

**Order of the step 4 removal.** The opponent's zero-liberty groups are removed first. This can free liberties for the active team's groups, so the active team's check runs on the updated board. After both removals, no group has zero liberties, because removal only adds liberties (Requirement 15.6).

### Life Generation

For each point, count Friendly and Enemy stones among its up to 8 Moore neighbors using precomputed neighbor tables. All results are written to a second array so updates are simultaneous (Requirement 4.2).

```ts
function lifeGeneration(board: Board): Board {
  // for each point p:
  //   b = black neighbors, w = white neighbors
  //   if cell empty:
  //       if (b === 3) !== (w === 3): next = the team with exactly 3
  //       else next = empty            // includes b===3 && w===3
  //   else:
  //       f = friendly count, t = b + w
  //       next = (f >= 2 && f <= 3 && t <= 3) ? same : empty
}
```

Birth is decided by friendly count only. A point with exactly 3 black neighbors becomes black no matter how many white neighbors it has, unless it also has exactly 3 white neighbors, in which case it stays empty (Requirement 4.5). Survival requires 2 or 3 friendly neighbors and at most 3 neighbors in total. Because `f` is at most `t`, `f >= 2 && t <= 3` implies the stated `f` range.

### Repetition Rule Interface

```ts
interface RepetitionRule {
  readonly id: string;
  /** Called after Turn_Resolution for a placement. Return true if the move must be rejected. */
  isViolation(candidate: ResolvedPosition, history: HistoryView, config: GameConfig): boolean;
}
```

`PositionalSuperko` keeps a `Set<string>` of position keys (board string plus player to move) in the history view and returns true if the candidate key is in the set. A `BorderRule` slot exists in the registry but ships as an unimplemented stub, since Requirement 7.6 to 7.8 are optional. When implemented, it would skip the check while `turnNumber <= borderRuleGraceTurns`. The border definition stays open, as stated in requirements.md; the interface is the only commitment.

### Area Scoring

1. Flood fill each connected region of empty points through orthogonal neighbors.
2. For each region, collect the set of teams among bordering stones. If the set holds exactly one team, the region belongs to that team. A region with both teams, or with no bordering stones (an empty board), belongs to nobody.
3. `score(team) = stones(team) + ownedEmpty(team) + (team === white ? komi : 0)`.
4. Higher score wins. Equal scores are a draw. All stones count as alive (Requirement 8.7).

### Serializer

`serialize` writes JSON with a `version` field:

```json
{
  "version": 1,
  "config": { "size": 9, "komi": 6.5, "lifeActivationTurn": 5, "borderRuleGraceTurns": 20, "repetitionRule": "positional-superko" },
  "moves": [ { "type": "place", "point": 40 }, { "type": "pass" } ],
  "resigned": null
}
```

Storing the config and move list is enough to rebuild state because the engine is deterministic. `parse` validates with a schema, then **replays the moves from an empty board** and returns the resulting state. This gives replay determinism by construction (Requirement 14.5) and rejects any move list that the engine would not accept. The serialized text is derived from config and moves only, so serialize, parse, serialize gives the same text (Requirement 14.3). Errors return `{ ok: false, error }` and never throw into the caller's game (Requirement 14.4).

### Renderer

- Draws grid, hover highlight (9.2), stones with team-specific shapes (black filled circle, white ring with an inner mark) so that color alone is not the only cue (9.8), the Life preview overlay (9.3), and a status bar with turn, counts, komi, and Life active flag (9.4).
- Input uses Pointer Events, which cover mouse and touch (9.9).
- `playTrace(trace, { reducedMotion })` plays removals as a 250 ms diagonal wipe, all removals in a step at the same time (9.10, 9.11, 9.13). Births are drawn instantly (9.12). When `reducedMotion` is true (from `prefers-reduced-motion` or a user toggle), results are drawn without animation (9.14).
- Per Requirement 5.6, the renderer shows the board after step 2, then plays the Life step (deaths animated, births instant), then shows the board after step 4. The preview option shows the points that would be born or die in the next generation by running `lifeGeneration` on the current board.

### GameController (Client)

Owns the current `GameState`, the mode (local, single, online), and the undo stack. In local mode it applies actions directly. In single-player mode it also posts the state to the AI worker when it is the computer's turn. In online mode it sends actions to the server and applies the server's broadcast instead of applying locally; it may run `applyAction` locally only to preview. Undo is disabled online (12.13). In local and single modes the state is saved to `localStorage` after each turn and restored on load (10.5).

Undo in single-player mode pops back to before the human's last action, which removes the computer's reply too (9.6).

### Computer_Player

```ts
interface AIRequest { state: GameState; budgetMs: number }   // budgetMs default 3000
type AIResponse = { action: Action }
```

Algorithm (flat Monte Carlo):

1. `candidates = legalMoves(state)` plus `pass`. To control cost on 19x19, restrict candidates to points within 2 of an existing stone, plus a few center points on an empty board, and always include pass.
2. Until the time budget ends, round-robin over candidates. For each, apply it with `applyAction`, then play a random playout of a fixed maximum length (for example 40 plies) using random legal moves, and score with `scoreArea` at the end. Playouts that hit the length limit are scored by the same function.
3. Return the candidate with the best win rate. Fall back to `pass` if no candidate is legal.

The budget (3000 ms) leaves margin under the 5 s limit (Requirement 11.4). The worker only emits actions that came from `legalMoves` or `pass`, and the controller still passes the action through `applyAction`, so an illegal action is impossible to apply (11.6). The engine's seeded PRNG is injected by the worker, so the engine remains deterministic.

### Game_Server

```mermaid
stateDiagram-v2
    [*] --> Waiting: create room
    Waiting --> Playing: second player joins
    Playing --> Paused: a client disconnects (120 s window)
    Paused --> Playing: reconnect with token
    Paused --> Ended: window expires (connected player wins)
    Playing --> Ended: two passes or resign
    Ended --> [*]: room deleted after 1 hour
    Waiting --> [*]: last client gone for 1 hour
```

- `RoomManager` creates rooms with unique codes (6 characters from an unambiguous alphabet, checked against existing rooms), owns timers for reconnection windows and room expiry, and routes messages.
- `Room` holds the `GameState`, the two seats (`{ team, token, socket | null }`), and the creator's `GameConfig` (13.6).
- Tokens are random 128-bit values issued at join time. They are never placed in the Share_Link (12.22).
- Every inbound message passes a size cap (for example 4 KB) and a `zod` schema check. Failures are discarded (12.15).

### Wire Protocol

| Direction | Message | Purpose |
|---|---|---|
| C to S | `create { config }` | New room (12.1) |
| C to S | `join { code }` | Join room (12.2) |
| C to S | `reconnect { code, token }` | Resume seat (12.11) |
| C to S | `action { action }` | Place, pass, or resign |
| S to C | `created { code, token, team }` | Room created |
| S to C | `joined { code, token, team }` | Seat assigned |
| S to C | `start { config, state }` | Game start (12.5) |
| S to C | `update { action, state, trace }` | Accepted action (12.7) |
| S to C | `rejected { reason }` | Rejected action (12.8) |
| S to C | `error { code, message }` | Unknown or full room (12.3, 12.4) |
| S to C | `opponent-disconnected` / `opponent-reconnected` | Presence (12.10) |
| S to C | `ended { winner, reason }` | Game over |

### Share Link

The link has the form `https://<host>/?room=<CODE>`. On load, if `room` is present, the client sends `join` automatically (12.19). On error it shows the server message and a manual code input (12.20, 12.21). The copy control calls `navigator.clipboard.writeText`. If the API is missing or rejects, the UI shows the link as selected text (12.17, 12.18).

## Data Models

```ts
interface GameState {
  config: GameConfig;
  board: Uint8Array;            // length size*size
  toMove: Team;
  turnNumber: number;           // starts at 1
  consecutivePasses: number;    // 0..2
  status: 'playing' | 'ended';
  result?: GameResult;
  history: HistoryEntry[];      // one per resolved turn
  positionKeys: Set<string>;    // keys after each resolution, includes the initial empty position
}

interface HistoryEntry {
  action: Action;
  team: Team;
  turnNumber: number;
  positionKey: string;
}

interface TurnTrace {
  afterStep2: Uint8Array;       // board after placement and first Go capture
  afterStep4: Uint8Array;       // board after Life and second Go capture
  removedByGo: Point[];         // step 2
  died: Point[];                // step 3
  born: Point[];                // step 3
  removedByGoAfterLife: Point[];// step 4
}

interface GameResult {
  winner: Team | 'draw';
  reason: 'passes' | 'resign' | 'disconnect';
  scores?: { black: ScoreBreakdown; white: ScoreBreakdown };
}

interface ScoreBreakdown { stones: number; area: number; komi: number; total: number }

interface Room {
  code: string;
  config: GameConfig;
  state: GameState | null;
  seats: Record<Team, { token: string; connected: boolean; disconnectedAt?: number } | null>;
  expiresAt?: number;
}
```

Notes:

- `positionKeys` and `history` can be rebuilt from the move list, so only config and moves are persisted (see Serializer).
- Undo stores previous `GameState` snapshots in the controller. Snapshots are small (at most 361 bytes of board plus metadata).
- The client never stores the Player token in the URL. It keeps it in `sessionStorage` for reconnection.

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Reflection Notes

Redundancy removed from the prework list:

- 2.1, 3.3, 5.2, 6.1, 15.8 are covered by the turn-resolution reference property (Property 9).
- 3.2 and 3.4 are one property. 4.1 to 4.8 are one property checked against a per-cell reference. 4.9 and 15.5 are one property. 15.2 and 15.3 are one property.
- 5.3 and 5.4 are one property. 7.2 and 7.4 are one property. 8.2 to 8.6 are one scoring property. 12.16 and 12.22 are one share-link property. 13.3 and 13.4 are one config property. 14.1 to 14.3 and 10.5 are one round-trip property. 11.1 and 11.6 are one property. 15.1 and 13.5 are one property.
- The rest are UI, integration, or smoke checks and are listed in the Testing Strategy.

### Property 1: Neighbor tables are bounded, symmetric, and sized by position

*For any* board size in {9, 13, 19} and any point, every orthogonal and Moore neighbor lies inside the board, neighbor relations are symmetric (if A is a neighbor of B then B is a neighbor of A), and the neighbor counts are 2/3/4 orthogonal and 3/5/8 Moore for corner, edge, and interior points respectively, with no wrap-around.

**Validates: Requirements 1.4**

### Property 2: Groups partition stones and liberties are empty orthogonal neighbors

*For any* board, the computed groups partition the set of stones, each group contains stones of one team and is connected through orthogonal neighbors, no two distinct same-team groups are orthogonally adjacent, and the liberties of each group are exactly the empty points that are orthogonal neighbors of a group stone.

**Validates: Requirements 3.1**

### Property 3: Capture removes exactly the zero-liberty groups

*For any* board and team, capturing that team's zero-liberty groups sets every stone of those groups to empty, leaves every other point unchanged, and leaves no group of that team with zero liberties.

**Validates: Requirements 3.2, 3.4**

### Property 4: Life generation matches the per-cell rules

*For any* board, every point of `lifeGeneration(board)` equals the value given by the rules in Requirement 4, evaluated on the pre-generation board only: an empty point becomes black if it has exactly 3 black Moore neighbors and not exactly 3 white ones, becomes white in the mirrored case, and stays empty otherwise; a stone survives if and only if it has 2 or 3 friendly Moore neighbors and at most 3 Moore neighbors in total. The result is the same when points are evaluated in any order.

**Validates: Requirements 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8**

### Property 5: Life generation is team-symmetric

*For any* board, swapping all black and white stones, running a Life generation, and swapping again produces the same board as running a Life generation directly.

**Validates: Requirements 4.9, 15.5**

### Property 6: Life generation is mirror-symmetric

*For any* board, mirroring horizontally, running a Life generation, and mirroring again produces the same board as running a Life generation directly.

**Validates: Requirements 15.4**

### Property 7: Life generation preserves size and the empty board

*For any* board, the result of a Life generation has the same size, and *for any* board size, a Life generation on a board with no stones returns a board with no stones.

**Validates: Requirements 15.2, 15.3**

### Property 8: Rejected actions leave the state unchanged

*For any* reachable game state and any action that `applyAction` rejects (occupied point, suicide, repetition, any action after the game has ended), the returned result is a rejection with the matching reason, the original state is unchanged, and the same player remains to move. Conversely, *for any* placement on an occupied point, and *for any* action on an ended game, the result is a rejection.

**Validates: Requirements 2.2, 2.3, 2.5**

### Property 9: Turn resolution equals the specified step sequence

*For any* reachable game state and any accepted action (placement or pass), the resulting board equals the board produced by an independent reference that applies, in order: placement (if any), Go capture of enemy groups with zero liberties, one Life generation if and only if `turnNumber >= lifeActivationTurn`, Go capture of zero-liberty groups (opponent first, then active player), and the active player switches. The turn number increases by one. When `turnNumber < lifeActivationTurn`, no point changes except the placed point and captured points.

**Validates: Requirements 2.1, 3.3, 5.1, 5.2, 5.3, 5.4, 6.1, 15.8**

### Property 10: No zero-liberty group remains after resolution

*For any* reachable game state and any accepted action, the resulting board contains no group with zero liberties.

**Validates: Requirements 15.6**

### Property 11: Resolved positions are recorded

*For any* reachable game state and any accepted action, the history grows by exactly one entry, and the last entry's position key equals the key computed from the resulting board and player to move.

**Validates: Requirements 5.5**

### Property 12: Superko is enforced on the post-resolution position

*For any* game played to any length under positional superko, no accepted placement produces a position key that already occurred earlier in the game, and *for any* placement whose post-resolution position key is already in the history, the engine rejects it with reason `repetition`.

**Validates: Requirements 7.2, 7.4**

### Property 13: Two passes or a resignation end the game

*For any* reachable game state, two consecutive passes set the status to `ended` with a computed score, and a resignation by either player sets the status to `ended` with the other player as winner.

**Validates: Requirements 6.2, 6.3**

### Property 14: Area scoring follows ownership and the score formula

*For any* board and komi, an empty region is owned by a team if and only if it is non-empty in size and all stones bordering it belong to that team; regions bordering both teams or no stones are owned by nobody. Each team's score equals its stone count plus its owned empty points, plus komi for white. The winner is the team with the higher score, and equal scores give a draw.

**Validates: Requirements 8.2, 8.3, 8.4, 8.5, 8.6**

### Property 15: The engine is deterministic and config is fixed

*For any* state and action, applying the action twice from copies of the same state gives equal results, and *for any* sequence of actions the `config` of every intermediate state equals the initial `config`.

**Validates: Requirements 15.1, 13.5**

### Property 16: Serialization round trip

*For any* reachable game state, `parse(serialize(state))` yields a state equal to the original (config, board, history, player to move, status), and `serialize(parse(serialize(state)))` equals `serialize(state)`. The same property covers a state saved to and restored from local storage.

**Validates: Requirements 14.1, 14.2, 14.3, 10.5**

### Property 17: Replay determinism

*For any* reachable game state, replaying its recorded move history from an empty board with its config produces the same board, player to move, and turn number.

**Validates: Requirements 14.5**

### Property 18: Invalid serialized text is rejected without throwing

*For any* text that is not valid serializer output (random strings, valid JSON with wrong shape, or valid output with mutated fields, including move lists the engine would reject), `parse` returns an error result with a message and does not throw.

**Validates: Requirements 14.4**

### Property 19: Config validation accepts exactly the allowed ranges

*For any* candidate config, `validateConfig` accepts it if and only if size is in {9, 13, 19}, `lifeActivationTurn` is an integer from 1 to 50, `borderRuleGraceTurns` is an integer from 0 to 100, and the other fields are of the right type. A rejected value leaves the previous config unchanged.

**Validates: Requirements 13.3, 13.4**

### Property 20: Undo restores the earlier state

*For any* reachable game state in local mode and any accepted action, undoing after the action returns a state equal to the state before the action. In single-player mode, undoing after a human action and the computer reply returns the state before the human action.

**Validates: Requirements 9.6**

### Property 21: Life preview equals the next generation difference

*For any* board, the previewed born points are exactly the points that are empty on the board and non-empty in `lifeGeneration(board)`, and the previewed dying points are exactly the points that are non-empty on the board and empty in `lifeGeneration(board)`.

**Validates: Requirements 9.3**

### Property 22: The computer chooses only legal actions

*For any* reachable game state in which it is the computer's turn, and any small time budget, the action returned by the Computer_Player is either `pass` or a placement that `applyAction` accepts.

**Validates: Requirements 11.1, 11.6**

### Property 23: The room rejects out-of-turn and illegal actions

*For any* room in the playing state and any action submitted by either seat, the room accepts it if and only if it comes from the seat whose turn it is and `applyAction` accepts it; otherwise the room state is unchanged and a rejection with a reason is returned. This property is tested on the `Room` class without sockets.

**Validates: Requirements 12.8**

### Property 24: Message validation accepts valid messages and discards others

*For any* inbound payload, the validator accepts it if and only if it is within the size limit and matches one of the protocol schemas; *for any* discarded payload, the room state is unchanged.

**Validates: Requirements 12.15**

### Property 25: Room codes are unique

*For any* number of room creations (up to the test limit), all generated room codes are distinct and match the code format.

**Validates: Requirements 12.1**

### Property 26: Share link round trip contains no token

*For any* valid room code and player token, parsing the Share_Link built for that code returns the same code, and the link text does not contain the token.

**Validates: Requirements 12.16, 12.22**

## Error Handling

| Condition | Where | Behavior |
|---|---|---|
| Placement on occupied point, out of bounds | Engine | `{ ok: false, reason }`, state unchanged, UI shows message and keeps the same player (2.2, 2.4) |
| Suicide | Engine | Reject with `suicide` (2.3) |
| Repetition | Engine | Reject with `repetition`, UI states the move repeats an earlier position (7.3) |
| Action on ended game | Engine | Reject with `game-over` (2.5) |
| No legal placement | Controller / Room | Submit `pass` automatically (6.4) |
| Out-of-range config value | `validateConfig` | Return error, keep previous setting (13.4) |
| Invalid or incompatible saved JSON | Serializer | Return `{ ok: false, error }`, current game untouched. `localStorage` restore failure starts a new game and shows a notice (14.4, 10.5) |
| `localStorage` unavailable or full | Client | Game continues without persistence, one-time warning |
| Unknown or full room code | Server | `error` message with description (12.3, 12.4); client offers manual code entry (12.20) |
| Out-of-turn or illegal online action | Server | `rejected` message, room state unchanged (12.8) |
| Malformed or oversize message | Server | Discard, log at debug level, no state change. Repeated violations close the socket (12.15) |
| Client disconnect | Server | Notify opponent, hold seat 120 s, end game with the connected player as winner on expiry (12.10 to 12.12) |
| Reconnect with wrong token | Server | `error`, seat untouched |
| AI worker crash or timeout | Client | After budget plus 2 s grace, terminate the worker, then play a random legal move, or pass if none exists |
| Clipboard API unavailable | Client | Show link as selectable text (12.18) |
| WebSocket drop on client | Client | Show reconnecting banner, retry with backoff using the stored token within the window |
| Room expiry | Server | Close sockets and delete room 1 hour after game end or last disconnect (12.14) |

The engine never throws for invalid player input. It returns rejections. Exceptions are reserved for programming errors (for example a board of the wrong length).

## Testing Strategy

### Approach

Property-based testing applies to this feature. The engine is a set of pure functions with a large input space (boards, move sequences, configs, serialized text), and the requirements state universal rules and invariants. Tests use **Vitest** with **fast-check** (Requirement 16.6). Property-based testing is not implemented from scratch.

### Property Tests

- Each of Properties 1 to 26 is implemented as **one** fast-check property test.
- Each runs a minimum of **100 iterations** (`fc.assert(..., { numRuns: 100 })`; use more for Life and turn-resolution properties, such as 500).
- Each test carries a comment tag in this format: `Feature: go-life-game, Property N: <property text>`.
- Properties 4 to 7, 14, and 21 operate on random boards. Generators produce boards of sizes 9, 13, and 19 with a stone density drawn from 0 to 60 percent, plus a biased generator that places exactly-3-neighbor patterns to hit the birth edge case in Requirement 4.5.
- Properties 8 to 13, 15 to 17, and 20 use a **reachable-state generator**: start from `newGame(config)` and apply a random sequence of actions drawn from `legalMoves` and `pass`, with small boards (9x9) and low activation turns (1 to 10) so that Life and captures occur often. Rejected random actions are also generated to cover rejection paths.
- Property 9 compares `applyAction` with a slow, independent reference implementation written in the test file (naive neighbor scans, no shared helper with the engine other than types).
- Property 12 uses a 5x5-like cramped play style on 9x9 with many Life oscillators to provoke repeated positions.
- Properties 18 and 24 use string, JSON, and mutated-valid-output generators, including oversize payloads.
- Property 22 runs the AI search in-process with a 20 ms budget.
- Properties 23 to 26 run against `Room`, `RoomManager.createCode`, and the share-link helpers without opening sockets.

### Unit Tests (Example-Based)

- Setup: default size 19, default komi 6.5, default activation turn 15, empty board, Black first (1.1 to 1.3, 1.5, 13.2).
- Classic Go cases: capture of a single stone, capture that fills the placer's own last liberty (3.3), snapback, suicide rejection.
- Life examples: blinker, block, a stone with 3 friendly and 1 enemy neighbors is removed (4.8), a point with exactly 3 neighbors of each team stays empty (4.5), birth at an edge.
- Turn flow: a pass still runs Life after activation (5.2), two passes end the game (6.2), a player with no legal placement is passed (6.4).
- Repetition: stub `RepetitionRule` can be injected (7.5).
- Scoring: draw, komi decides the winner, region bordering both teams is unowned, stones on the board at end count as alive (8.7).
- Serializer: a known JSON fixture parses to a known state, `version` mismatch gives an error.
- Renderer: animation scheduler tests with fake timers confirm 250 ms duration, simultaneous start for all removed points in a step, immediate births, and no animation under reduced motion (9.10 to 9.14). Canvas drawing gets snapshot tests of a few fixed boards. Hover highlight, status bar, controls, rules panel, and shape-based team marks (9.2, 9.4, 9.5, 9.7, 9.8) get DOM or snapshot tests.
- Controller: mode selection, team selection against the computer, local storage restore (10.1 to 10.5, 11.2), Undo disabled online (12.13), share-link auto-join, error fallback to manual entry, clipboard success and fallback (12.17 to 12.21).

### Integration Tests

- Server with real `ws` clients and fake timers: create and join (12.1 to 12.5), server authority and broadcast (12.6, 12.7), disconnect notification, reconnect with token inside 120 s, forfeit after the window, room deletion after 1 hour (12.10 to 12.12, 12.14), creator config applied to both players (13.6).
- AI timing: on an empty 19x19 board and a mid-game 19x19 board, the Computer_Player replies in under 5 seconds (11.4). The worker keeps the main thread responsive (11.7), checked by confirming that a message posted to the main thread during search is handled before the search ends.

### Smoke Checks

- The engine package builds with no DOM lib and no Node types, and a lint rule forbids importing `window`, `document`, `fs`, or `process` in it (15.7).
- Client and server import the same `engine` package (12.9). Build uses TypeScript, Vite, Node.js with `ws`, and Canvas or SVG rendering (16.1 to 16.5).

### Not Covered by Automated Tests

- Optional Border-based Repetition_Rule (7.6 to 7.8): not implemented in the first version, so no tests exist. They are added if the rule is built.
- Computer_Player strength improvements (11.5): out of scope for the first version.

### Open Items and Assumptions

These follow the assumptions in requirements.md.

- Border definition (open question 1): not defined. The `RepetitionRule` interface is the only commitment, and superko is active.
- Life activation range 1 to 50 (open question 2): used in Property 19.
- Board display between capture and Life (open question 3): the renderer shows the board after step 2, then the Life step, then the board after step 4, using `TurnTrace`, plus the one-step preview (5.6).
- Position key for superko includes the player to move, matching the Position glossary term. If board-only keys are preferred, only `positionKey()` changes.
- A `pass` is never rejected for repetition, so a game cannot stall when every placement is a repeat. The engine treats such a player as having no legal placement.
