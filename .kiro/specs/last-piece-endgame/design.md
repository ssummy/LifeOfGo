# Design Document: Last-Piece Endgame

## Overview

Add an elimination win condition to the engine. If a team loses its last stone during a turn resolution that belongs to round 6 or later (that is, after the fifth round has completed), the other team wins immediately with a new result reason, `'elimination'`. The rule lives entirely in `applyAction` (`packages/engine/src/turn.ts`). The client, server, protocol, AI and spectator all consume `GameState.status` and `GameState.result`, so they pick up the new ending with small, mostly type-level changes.

The rule is configurable through one new `GameConfig` field, `eliminationRound` (default 5, `0` disables). Because saved games and shared online states are stored as config plus a move list and are replayed on load, the serializer treats a missing `eliminationRound` as `0`. This keeps pre-existing saves replayable exactly as they were played.

The design language is TypeScript, matching the monorepo. This document uses the Diagrams & Interfaces plus Code-First format. The Correctness Properties section is added after requirements are derived (design-first workflow, Phase 2).

## Findings from the current code

| Area | Current behaviour | Relevance |
|---|---|---|
| Turn model (`turn.ts`) | `turnNumber` starts at 1 and increments on every action by either player. `history` has one entry per resolved action. Black always moves on odd `turnNumber`. | A "round" is not modelled. It must be derived: round = `ceil(turnNumber / 2)`. |
| Resolution order (`turn.ts`) | Place, Go capture of adjacent enemies, suicide check, Life (when `turnNumber >= lifeActivationTurn`), Go capture of zero-liberty groups (opponent first, then mover). | Stones can disappear in step 2 (Go) or step 4 (Life and Go). Life can kill either team's stones, including the mover's own. |
| Game end | Only two consecutive passes (area score, reason `'passes'`), `resign`, and server-side `disconnect` forfeit. | Elimination is a fourth ending. |
| `lifeActivationTurn` | Compared with `turnNumber`, so it counts plies. Default 5 means Life starts in round 3. | "Round 5" in this feature is not "turn 5". Naming must be explicit. |
| `GameResult` | `reason: 'passes' \| 'resign' \| 'disconnect'`, optional `scores`. | Add `'elimination'`. `scores` is omitted for it. |
| Serializer | `serialize` writes `{version: 1, config, moves, resigned}`. `parse` calls `validateConfig` (which fills missing fields from `DEFAULT_CONFIG`) and replays every move through `applyAction`. | A new default would silently change how old saves replay. |
| Protocol (`protocol.ts`) | `configSchema` is `.strict()`. The `ended` message has `reason: z.enum(['passes','resign','disconnect'])`. The `state` is the serializer wire form. | Both need the new field and reason. |
| Server (`room.ts`) | `Room.submit` calls `applyAction` and the auto-pass loop only runs while `status === 'playing'`. `onAction` broadcasts `update` messages and then `onGameEnded(winner, reason)` when the final state is ended. | Works unchanged once the engine ends the game. Only types need widening. |
| Client controller | Online mode ignores local rules and trusts `update` and `ended`. Local and single modes use `applyAction` and then `commit`. | No logic change. |
| AI (`ai/search.ts`) | `evaluate` returns the winner from `state.result` if set, otherwise from `scoreArea`. Playouts stop when `status !== 'playing'`. | Elimination terminal states are scored as an outright win or loss automatically. |
| Spectator | `SpectatorController.step` ends playback when `result.state.status === 'ended'`. `controlsFor` keys off `status`. | No logic change. |
| Result panel (`ui/format.ts`, `resultView`) | Headline from `winner` and `reason` (resign, disconnect, else score wording). Score rows from `result.scores`. | Needs an elimination headline. The draw case needs its own wording. |

## Open Questions and Recommended Defaults

Each item is a decision the user should confirm. The rest of this document is written against the recommended default.

| # | Question | Options | Recommended default |
|---|---|---|---|
| Q1 | What counts as a round? | (a) One ply, as `turnNumber` does today. (b) One Black action plus one White action. | (b). Round `r` covers `turnNumber` `2r-1` and `2r`. This matches the everyday meaning of "round". It differs from `lifeActivationTurn`, which counts plies, so docs and UI must say "round" for this rule and "turn" for the Life rule. |
| Q2 | Meaning of "after the fifth round". | (a) The rule is armed from the first ply of round 6 (`turnNumber >= 11`). (b) It is also armed during round 5. | (a). An elimination during rounds 1 to 5 (plies 1 to 10) does not end the game. An elimination caused by any resolution with `turnNumber >= 11` does. |
| Q3 | What does "last piece" mean? | (a) A team's stone count goes from at least 1 to 0 during one resolution. (b) A team simply has 0 stones after round 5. | (a). A team that has not yet placed a stone (for example White on ply 1) has not lost a piece. If a team was already at 0 stones before round 6 began (wiped out in rounds 1 to 5), the game continues and no retroactive win is awarded. A stone count is "pieces on the board"; there is no hand or reserve. |
| Q4 | Simultaneous wipe-out (both teams reach 0 stones in the same resolution, for example by Life). | (a) Draw. (b) The mover loses. (c) The mover wins. | (a) Draw with reason `'elimination'`. Neither team has a surviving piece, so neither can be "the surviving player". |
| Q5 | Which event wins when elimination coincides with the second consecutive pass? | (a) Elimination first. (b) Area score first. | (a). Elimination is checked before the pass-pair check, so reason is `'elimination'`. |
| Q6 | Does the mover's own Life-induced loss count? Example: Life kills the mover's last stone while the opponent keeps stones. | (a) Yes, the opponent wins. (b) No. | (a). The rule is about the board state after resolution, not about who caused it. |
| Q7 | Should the rule be configurable? | (a) Fixed constant. (b) New config field. | (b). Add `eliminationRound: integer 0..100`, default 5, `0` disables. The field flows through `validateConfig`, `Room`, the `create` message, and the serializer. It is not exposed in the setup UI by this feature unless requested. |
| Q8 | Saved-game and shared-state compatibility. | (a) Bump `SERIALIZER_VERSION` to 2. (b) Keep version 1 and make the new field optional on read. | (b). `parse` treats an absent `eliminationRound` as `0` (rule off). `serialize` always writes the field. Old saves replay move for move with the same outcome. New games default to 5. No version bump, so `wireStateSchema` (`version: z.literal(1)`) is unchanged. |
| Q9 | Mixed client and server versions online. | (a) Support. (b) Require same release. | (b). The `ended` message gains a new enum value, which an older client rejects as an invalid message. Client and server ship together. No negotiation is added. |
| Q10 | Should `GameResult` record which team was eliminated? | (a) Derive it from `winner`. (b) Add a field. | (a). Winner `black`/`white` means the other team was eliminated. Winner `'draw'` with reason `'elimination'` means both were. |
| Q11 | Should the UI show a round counter or "elimination armed" indicator? | Yes or no. | No, out of scope. Optional follow-up: add `round` to `StatusInfo`. |

## Architecture

```mermaid
graph TD
    CFG[config.ts: eliminationRound] --> TURN[turn.ts: applyAction]
    TURN -->|status ended, reason elimination| STATE[GameState.result]
    STATE --> SER[serializer.ts: replay of moves]
    STATE --> ROOM[server room.ts: Room.submit / onAction]
    ROOM -->|update + ended| PROTO[protocol.ts: ended.reason enum, configSchema]
    PROTO --> NET[client NetClient / GameController online]
    STATE --> GC[GameController local and single]
    STATE --> AI[ai/search.ts evaluate]
    STATE --> SPEC[SpectatorController]
    GC --> UI[ui/format.ts resultView]
    NET --> UI
    SPEC --> UI
```

The engine is the only place where the rule is decided. Every other package reads the outcome.

## Sequence Diagrams

### Local, AI and spectator play

```mermaid
sequenceDiagram
    participant C as Controller (Game or Spectator)
    participant E as engine.applyAction
    participant U as UI

    C->>E: applyAction(state, action)
    E->>E: stonesBefore = countStones(state.board)
    E->>E: place, Go capture, Life, Go capture
    E->>E: stonesAfter = countStones(board)
    E->>E: detectElimination(rule, turnNumber, before, after)
    E-->>C: ok, state (status ended, result reason elimination)
    C->>U: emit state
    U->>U: resultView(result) shows elimination headline
```

### Online play

```mermaid
sequenceDiagram
    participant P as Player client
    participant S as RoomManager / Room
    participant E as engine.applyAction
    participant O as Opponent client

    P->>S: action
    S->>E: applyAction(authoritative state, action)
    E-->>S: ok, state ended by elimination
    S-->>P: update (serialized state, trace)
    S-->>O: update (serialized state, trace)
    S-->>P: ended {winner, reason: elimination}
    S-->>O: ended {winner, reason: elimination}
    Note over S: Room TTL timer starts. Reconnect replays moves, so the client re-derives the same result.
```

## Components and Interfaces

### Engine: config (`packages/engine/src/config.ts`, `types.ts`)

```ts
export interface GameConfig {
  // ...existing fields
  /**
   * Integer 0..100. Elimination ends the game when a team loses its last stone during a
   * resolution whose round is greater than this value. 0 disables the rule.
   * Round r covers turnNumber 2r-1 and 2r.
   */
  eliminationRound: number;
}

export const DEFAULT_CONFIG: Readonly<GameConfig> = Object.freeze({
  // ...existing
  eliminationRound: 5,
});
```

`validateConfig` already iterates `Object.keys(DEFAULT_CONFIG)`. Add one range check (`isInt(merged.eliminationRound, 0, 100)`) with the message `eliminationRound must be an integer from 0 to 100`.

### Engine: elimination detection (`packages/engine/src/turn.ts`)

```ts
export type Elimination = { winner: Team | 'draw' } | null;

/** Round that contains a given turn number. turnNumber 1,2 -> round 1; 3,4 -> round 2. */
export function roundOf(turnNumber: number): number;

/** Number of stones per team on a board. */
function countStones(board: Uint8Array): { black: number; white: number };

/** Pure rule. `turnNumber` is the number of the resolving action. */
export function detectElimination(
  eliminationRound: number,
  turnNumber: number,
  before: { black: number; white: number },
  after: { black: number; white: number },
): Elimination;
```

`applyAction` computes `before` from `state.board` at entry and `after` from the final board. It calls `detectElimination` after the repetition check and before the pass-pair check.

### Engine: result type (`types.ts`)

```ts
export interface GameResult {
  winner: Team | 'draw';
  reason: 'passes' | 'resign' | 'disconnect' | 'elimination';
  scores?: { black: ScoreBreakdown; white: ScoreBreakdown }; // omitted for 'elimination'
}
```

### Engine: serializer (`serializer.ts`)

`serialize` writes `eliminationRound` inside `config`. `parse` applies this rule before calling `validateConfig`:

```ts
// legacy saves and shared states predate the rule
const rawConfig = { ...data.config };
if (rawConfig.eliminationRound === undefined) rawConfig.eliminationRound = 0;
```

Replay then ends a game on elimination exactly where the live game ended. If a replayed move follows an eliminating move, `applyAction` returns `game-over` and `parse` fails with `move N: rejected (game-over)`. That cannot happen for states produced by this engine version.

### Protocol (`packages/protocol/src/protocol.ts`)

- `configSchema`: add `eliminationRound: z.number().int().min(0).max(100)`. The `create` message already uses `configSchema.partial()`, so a creator may omit it and the server default (5) applies.
- `wireStateSchema.config` uses `configSchema`, which is strict. Serialized states from the new engine always include the field. Legacy wire states do not occur, because rooms are in-memory only.
- `ended.reason`: `z.enum(['passes', 'resign', 'disconnect', 'elimination'])`.

### Server (`packages/server/src/room.ts`)

No behaviour change. `RoomManager.onGameEnded` and `Room.forfeit` use a hand-written reason union. Replace it with `GameResult['reason']`. The existing auto-pass loop already stops when `state.status` is not `'playing'`.

### Client

- `ui/format.ts` `resultView`: add the elimination wording.
  - Winner `black`/`white`, reason `'elimination'`: headline `"<Team> wins by elimination."`, no score rows.
  - Winner `'draw'`, reason `'elimination'`: headline `"The game is a draw. Both players lost their last piece."`
- `GameController` online `'ended'` handler: its inline reason type follows `ServerMessage`, so no code change beyond the widened type.
- `AI search.ts`: no change. `evaluate` reads `state.result.winner`. Playouts end early on elimination, so playouts become shorter.
- `SpectatorController`, `spectatorModel`: no change.

## Data Models

```ts
type Elimination = { winner: Team | 'draw' } | null;

// GameResult example, Black eliminated White in round 7
const result: GameResult = { winner: 'black', reason: 'elimination' };

// Serialized state
{
  "version": 1,
  "config": { "size": 9, "komi": 6.5, "lifeActivationTurn": 5, "borderRuleGraceTurns": 20,
              "repetitionRule": "positional-superko", "eliminationRound": 5 },
  "moves": [ /* ... */ ],
  "resigned": null
}
```

Validation rules:
- `eliminationRound` is an integer in 0..100. Any other value is rejected with a `ConfigError` on field `eliminationRound`.
- A result with reason `'elimination'` has no `scores`.

## Algorithmic Pseudocode

### detectElimination

```ts
function detectElimination(eliminationRound, turnNumber, before, after): Elimination {
  if (eliminationRound === 0) return null;
  if (roundOf(turnNumber) <= eliminationRound) return null;

  const blackLost = before.black > 0 && after.black === 0;
  const whiteLost = before.white > 0 && after.white === 0;

  if (blackLost && whiteLost) return { winner: 'draw' };
  if (blackLost) return { winner: 'white' };
  if (whiteLost) return { winner: 'black' };
  return null;
}
```

**Preconditions:**
- `turnNumber >= 1` and `eliminationRound` is an integer in 0..100.
- `before` and `after` are stone counts of the board before and after one full resolution.

**Postconditions:**
- Returns `null` when `eliminationRound === 0` or `roundOf(turnNumber) <= eliminationRound`.
- Returns a winner only for a team whose count went from positive to zero in this resolution.
- No side effects.

**Loop invariants:** N/A.

### applyAction (changed part only)

```ts
// at entry, after the 'game-over' check
const before = countStones(state.board);

// ... existing place/pass handling, Life, captures, repetition check ...

const after = countStones(board);
const elim = detectElimination(state.config.eliminationRound, state.turnNumber, before, after);

const next: GameState = { /* existing construction */ };

if (elim !== null) {
  next.status = 'ended';
  next.result = { winner: elim.winner, reason: 'elimination' };
} else if (consecutivePasses >= 2) {
  // existing area-scoring end
}
```

**Preconditions:** `state.status === 'playing'`, action is `place` or `pass` that passed validation (not rejected as occupied, suicide or repetition).

**Postconditions:**
- If `elim !== null`, `next.status === 'ended'`, `next.result.reason === 'elimination'`, and `next.result.scores === undefined`.
- If `elim === null`, behaviour is identical to the current engine.
- `state` is never mutated.
- The elimination check runs after the repetition check, so a placement rejected as `repetition` is still rejected even if it would have eliminated the opponent.

**Loop invariants:** `countStones` iterates the board once. Invariant: `black + white` equals the number of non-zero cells visited so far.

### Serializer legacy handling

```ts
ALGORITHM parse(text)
  ...
  rawConfig <- copy of data.config
  IF rawConfig.eliminationRound IS undefined THEN rawConfig.eliminationRound <- 0
  cfg <- validateConfig(rawConfig)
  ...
```

**Postcondition:** every state parsed from a text without `eliminationRound` has the rule disabled. `serialize(parse(t))` for such `t` writes `eliminationRound: 0`, and `parse(serialize(s))` is the identity for states of this version.

## Example Usage

```ts
// Elimination in round 6, default config
let s = newGame({ size: 9 });
// ... play until White has exactly one stone and it is Black's turn at turnNumber 11 ...
const r = applyAction(s, { type: 'place', point: capturingPoint });
// r.ok === true
// r.state.status === 'ended'
// r.state.result  -> { winner: 'black', reason: 'elimination' }

// Same capture in round 5 (turnNumber 9) does not end the game
// r.state.status === 'playing'

// Disabled
const g = newGame({ eliminationRound: 0 });

// Result panel
resultView({ winner: 'white', reason: 'elimination' });
// { headline: 'White wins by elimination.', rows: [] }
```

## Error Handling

### Invalid `eliminationRound` in config
**Condition:** a value that is not an integer from 0 to 100, from the `create` message or `validateConfig`.
**Response:** `validateConfig` returns `ok: false` with a `ConfigError` on `eliminationRound`. `newGame` throws `RangeError`. The server answers `error` with code `invalid-config`.
**Recovery:** the creator resubmits with a valid value or omits the field.

### Saved game that cannot replay
**Condition:** `parse` replays a move after an eliminating move.
**Response:** `parse` returns `{ ok: false, error: 'move N: rejected (game-over)' }`. `LocalStore.load` then returns the existing `error` notice and starts a new game.
**Recovery:** cannot occur for saves written by this version or for legacy saves (rule off).

### Older client connected to a newer server
**Condition:** a client that predates the new `ended` reason or the `eliminationRound` config field.
**Response:** the client's `validateServerMessage` rejects the message as invalid.
**Recovery:** reload to the matching release (Q9).

## Testing Strategy

### Unit tests (engine, `*.test.ts` next to the code)
- Round boundary: the same single-stone capture at `turnNumber` 10 keeps the game playing, and at `turnNumber` 11 ends it.
- White wipes out Black and Black wipes out White (turn parity), both after round 5.
- Life-caused wipe-out of the mover's last stone gives the opponent the win (Q6).
- Simultaneous wipe-out gives a draw (Q4).
- A team with 0 stones at ply 1 or 2 is not eliminated.
- A team already at 0 stones before round 6 does not trigger a win on later non-losing resolutions (Q3).
- Elimination wins over the second consecutive pass (Q5).
- `eliminationRound: 0` disables the rule. A custom value shifts the boundary.
- `validateConfig` rejects out-of-range and non-integer values.
- `parse` of a legacy text without `eliminationRound` replays a game that passed through a wipe-out and reaches the same final state as before.
- Protocol: `ended` with reason `'elimination'` validates. `configSchema` accepts and rejects the new field.
- `resultView` for both elimination variants.

### Property-based tests
**Library:** fast-check (add it if the repository does not already use it; check `package.json` before adding).
Candidate properties, finalised in Phase 2: serializer round trip with the new field; for any random legal game, `status === 'ended'` with reason `'elimination'` only when the final stone count of the loser is 0 and the resolving turn is in round 6 or later; applying the same action sequence twice gives identical results (determinism).

### Integration tests
- `room.test.ts`: a scripted online game that ends by elimination sends `update` then `ended` with reason `'elimination'` to both seats, and a reconnect after the end replays the same result.
- AI: `searchBestAction` on a position where one move eliminates the opponent chooses that move with a fixed seed and iteration budget.
- Spectator: a scripted AI-vs-AI game ending by elimination ends playback as Finished.

## Performance Considerations

`countStones` is two O(n) passes per resolution (before and after). Life generation is already O(n) with a larger constant, so the added cost is small, but MCTS playouts call `applyAction` many times. Verify with the existing AI time budget. If the cost is visible, count stones incrementally from the trace (`removedByGo`, `died`, `born`, `removedByGoAfterLife`) instead.

## Security Considerations

The server remains authoritative: clients cannot declare an elimination, because `Room.submit` runs the engine. The new config field is range-checked in both `configSchema` and `validateConfig`. The 4 KB inbound message cap is unaffected.

## Dependencies

No new runtime dependencies. Affected packages: `@go-life/engine`, `@go-life/protocol`, `@go-life/server` (types only), `@go-life/client` (result panel text, widened types).

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

Reflection on redundancy: the round-trip, replay and field-writing criteria (4.1, 4.3, 4.4) are covered by one serializer property. The boundary, disabled and custom-round criteria (1.1, 1.2, 1.4, 1.5, 3.2, 3.3) are covered by one `detectElimination` property. The engine-level property checks that `applyAction` agrees with that pure function on random games. Criteria classified as EXAMPLE or INTEGRATION (1.3, 2.1, 2.3, 3.1, 4.2, 4.5, 5.3 to 5.6, 6.2 to 6.4, 7.2 to 7.4) are covered by unit and integration tests in the Testing Strategy.

### Property 1: Round numbering

For any integer `turnNumber >= 1`, `roundOf(turnNumber)` equals `ceil(turnNumber / 2)`, so turn numbers `2r-1` and `2r` both map to round `r`.

**Validates: Requirements 1.6**

### Property 2: Elimination detection

For any `eliminationRound` in 0..100, any `turnNumber >= 1`, and any stone counts `before` and `after`, `detectElimination` returns `null` when `eliminationRound` is 0 or `roundOf(turnNumber) <= eliminationRound`. Otherwise it returns the other team as winner when only one team went from a positive count to 0, `draw` when both did, and `null` when neither did (including a team that was already at 0 before the resolution).

**Validates: Requirements 1.1, 1.2, 1.4, 1.5, 3.2, 3.3**

### Property 3: Engine ends the game exactly on elimination

For any legal game played from a valid config and any legal action, the resulting state has `status === 'ended'` with `result.reason === 'elimination'` if and only if `detectElimination` on the resolution's stone counts returns non-null. In that case `result.winner` equals the detected winner and `result.scores` is undefined.

**Validates: Requirements 1.1, 1.2, 2.2, 3.2**

### Property 4: Ended games reject further actions

For any state that ended by elimination and any action, `applyAction` returns the error `game-over` and leaves the state unchanged.

**Validates: Requirements 2.4**

### Property 5: Config validation of eliminationRound

For any numeric value `v`, `validateConfig` accepts a config with `eliminationRound = v` if and only if `v` is an integer from 0 to 100. Otherwise it reports an error on the field `eliminationRound`.

**Validates: Requirements 3.4**

### Property 6: Serializer round trip

For any legal game, including games that ended by elimination, `parse(serialize(game))` succeeds and yields a game with the same config (including `eliminationRound`), board, status and result.

**Validates: Requirements 4.1, 4.3, 4.4**

### Property 7: Protocol config schema

For any numeric value `v`, `configSchema` accepts `eliminationRound = v` if and only if `v` is an integer from 0 to 100.

**Validates: Requirements 5.1, 5.2**

### Property 8: Elimination result view

For any winner in `{black, white}` and a result with reason `elimination`, `resultView` returns a headline that names the winning team and the word "elimination", and returns no score rows.

**Validates: Requirements 6.1**

### Property 9: AI scores ended states by winner

For any ended state with a result winner of `black` or `white`, the AI `evaluate` function scores that state as a win for the winner and a loss for the other team, independent of the board contents.

**Validates: Requirements 7.1**

All of these tests use fast-check with at least 100 iterations. Each test carries a tag of the form `Feature: last-piece-endgame` followed by the property number and title.
