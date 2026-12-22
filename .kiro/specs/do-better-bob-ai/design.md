# Design Document

## Overview

This feature gives the existing Monte Carlo tree search (UCT) computer player the display name "UCT MCTS" and adds a second computer player, "Do Better Bob". Both players run behind the same Web Worker request/response flow. A player identifier on the request selects the algorithm. Single-player mode and Spectator mode let the user pick the player (one for the opponent, one per side for AI vs AI).

Bob is a one-ply greedy player. For every empty point in the 8-neighborhood of any piece, plus a pass, he calls the engine's `applyAction` to get the next state (placement, Go capture, one Life generation, follow-up capture). He scores each resulting board with a piece-count heuristic and plays a highest-scoring action, breaking ties with the injected random source.

### Design decisions

| Decision | Choice | Rationale |
| --- | --- | --- |
| Where Bob lives | New `packages/client/src/ai/bob.ts`, pure and worker-free, same style as `searchBestAction` | Testable in-process with an injected `rng`. Matches the existing split between `search.ts` and `ai.worker.ts`. |
| Player identity | String union `PlayerId = 'uct-mcts' \| 'do-better-bob'` in a new `players.ts`, carried on `AIRequest.player` | One optional field keeps the worker protocol and `AIClient` unchanged. A missing or unknown value maps to UCT MCTS (Requirement 9.5). |
| Dispatch | `handleAIRequest` in `search.ts` picks the algorithm | Tests and the worker already call this function. `bob.ts` imports only types from `search.ts`, so there is no runtime import cycle. |
| Heuristic arithmetic | Integer scores scaled by the board point count `N` | Ties are exact (no float comparison) and every ordering requirement can be checked with integer algebra. |
| Own weight vs enemy weight | Own weight `10N`, enemy weight `8N - 2e`, where `e` is the enemy count | Own weight is constant and always larger. Enemy weight lies in `(6N, 8N]` and rises as `e` falls. |
| Last enemy removed | Fixed bonus of `10,000,000` when `e = 0` | Exceeds the largest possible score with `e >= 1` (1,303,210 on 19x19). |
| Game-ending actions | Win `+1,000,000,000`, loss `-1,000,000,000`, draw `0` | A winning pass or placement outranks every heuristic score (Requirement 8.4). |
| Candidate radius | Chebyshev distance 1 (8 neighbors) for Bob | Required by Requirement 4. UCT keeps its radius-2 `candidatePoints` unchanged. |
| Persisting the opponent | Optional `opponent` field in the saved single-player game, version stays 1 | Old saves lack it and load as UCT MCTS. |

## Architecture

```mermaid
flowchart LR
  UI[GameUI setup form] -->|NewGameRequest: opponent, spectatorPlayers| Main[main.ts]
  Main --> GC[GameController]
  Main --> SC[SpectatorController]
  GC -->|AIRequest + player| AIC[AIClient / Worker]
  SC -->|AIRequest + player per side| AIC
  AIC --> W[ai.worker.ts]
  W --> H[handleAIRequest]
  H -->|do-better-bob| B[bobBestAction]
  H -->|uct-mcts or unknown| S[searchBestAction]
  B --> E[engine applyAction]
  S --> E
```

Turn flow for Bob:

```mermaid
sequenceDiagram
  participant C as Controller
  participant H as handleAIRequest
  participant B as bobBestAction
  participant E as Engine
  C->>H: AIRequest{state, seed, player: do-better-bob}
  H->>B: state, createRng(seed)
  B->>B: bobCandidatePoints(board)
  loop each candidate placement and pass
    B->>E: applyAction(state, action)
    E-->>B: ok(next state) or rejected
    B->>B: scoreResult(next, me)
  end
  B-->>H: random choice among max-score actions
  H-->>C: AIResponse{action}
  C->>E: applyAction (existing fallback if unusable)
```

## Components and Interfaces

### `ai/players.ts` (new, no imports)

```ts
export type PlayerId = 'uct-mcts' | 'do-better-bob';
export const PLAYER_IDS: readonly PlayerId[] = ['uct-mcts', 'do-better-bob'];
export const DEFAULT_PLAYER: PlayerId = 'uct-mcts';
export const PLAYER_NAMES: Record<PlayerId, string> = {
  'uct-mcts': 'UCT MCTS',
  'do-better-bob': 'Do Better Bob',
};
/** Narrows an arbitrary value; anything else is not a PlayerId. */
export function isPlayerId(v: unknown): v is PlayerId;
/** Unknown, missing, or malformed ids resolve to DEFAULT_PLAYER. */
export function resolvePlayer(v: unknown): PlayerId;
```

`ai/index.ts` adds `export * from './players'` and `export * from './bob'`.

### `ai/search.ts` (changed)

- `AIRequest` gains `player?: PlayerId`. The UCT algorithm, `candidatePoints`, `UCT_C`, `MAX_PLAYOUT_PLIES` and `tuning` are untouched (Requirement 1.3).
- `handleAIRequest` resolves `resolvePlayer(req.player)`. For `do-better-bob` it calls `bobBestAction(req.state, { rng: createRng(seed) })`. Otherwise it calls `searchBestAction` as before. The existing `try/catch` that returns a pass on any exception stays and covers both branches.

### `ai/bob.ts` (new)

```ts
import type { applyAction } from '@go-life/engine';
import type { Action, GameState, Team } from '@go-life/engine';
import type { Rng } from './search';

export const OWN_WEIGHT_PER_N = 10;      // own weight = 10 * N
export const ENEMY_BASE_PER_N = 8;       // enemy weight = 8 * N - 2 * e
export const ENEMY_SLOPE = 2;
export const NO_ENEMY_BONUS = 10_000_000;
export const WIN_SCORE = 1_000_000_000;
export const LOSS_SCORE = -1_000_000_000;
export const DRAW_SCORE = 0;

export interface BobOptions {
  rng: Rng;
  /** Test seam. Defaults to the engine's applyAction. */
  apply?: typeof applyAction;
}

/** Empty points among the 8 neighbors of any stone. On an empty board, the empty point nearest the center. */
export function bobCandidatePoints(board: Uint8Array): number[];

/** Integer heuristic from piece counts. `n` is the number of board points. */
export function heuristicScore(own: number, enemy: number, n: number): number;

/** Enemy weight used by heuristicScore for a given enemy count (e >= 1). */
export function enemyWeight(enemy: number, n: number): number;
export function ownWeight(n: number): number;

/** Score of a state reached after Bob moved, from `me`'s point of view. Handles ended games. */
export function scoreState(next: Pick<GameState, 'board' | 'status' | 'result'>, me: Team): number;

export function bobBestAction(state: GameState, options: BobOptions): Action;
```

**Heuristic.** With `N = size * size`, `own` the count of Bob's pieces and `e` the count of enemy pieces:

```
heuristicScore(own, e, N) = 10N * own  -  e * (8N - 2e)  +  (e == 0 ? 10_000_000 : 0)
```

The enemy weight is `8N - 2e`, so each enemy piece costs more as `e` shrinks. Worked values on 19x19 (`N = 361`): own weight 3610; enemy weight 2886 at `e = 1`, 2884 at `e = 2`, 2166 at `e = 361`.

**Candidates.** `bobCandidatePoints` marks the 8 neighbors of each non-empty cell (clamped at edges) and returns the empty marked points in ascending index order. If the board has no pieces it returns the empty point with the smallest distance to the center `(floor(size/2), floor(size/2))`, which is the center itself on an empty board.

**Selection (`bobBestAction`).**

1. If `state.status !== 'playing'`, return `pass`.
2. `me = state.toMove`. Build actions: one `place` per candidate point in ascending order, then `pass`.
3. For each action call `applyAction(state, action)`. Skip rejected results (Requirement 4.3). Compute `scoreState(result.state, me)`.
4. Track the maximum score and the list of actions that reach it.
5. If no action was accepted, return `pass` (Requirement 4.5). If the list has one entry, return it. Otherwise return `list[floor(rng() * list.length)]`, clamped to the last index.

`scoreState` returns `WIN_SCORE`, `DRAW_SCORE` or `LOSS_SCORE` when `status === 'ended'` (a double pass scored by `scoreArea`). Otherwise it counts cells on `next.board` after Life and captures, and returns `heuristicScore`. The current state is never modified: `applyAction` copies the board, and `bob.ts` never writes to `state`.

Only a pass can end the game in the one-ply search, and a pass is always among the actions, so a winning pass is chosen whenever one exists.

**Cost.** At most `N` placements plus a pass, each one `applyAction`. `applyAction` copies the board and the `positionKeys` set once per call. On 19x19 this is a few hundred calls per move, within the 500 ms target (Requirement 9.2). It is verified by a timed test, not assumed.

### `controller/GameController.ts` (changed)

- `StartOptions` gains `opponent?: PlayerId` (default `DEFAULT_PLAYER`). The controller stores it in a field `opponent`, set in `startNew` and `restore`, never changed by `undo` (Requirement 2.5).
- `maybeRequestAI` sends `{ state, budgetMs, player: this.opponent }`.
- The unusable-move notice becomes `${PLAYER_NAMES[this.opponent]} returned an unusable move.`
- New getter `getOpponent(): PlayerId`.
- The timeout and fallback logic is unchanged (Requirement 9.3).

### `controller/LocalStore.ts` (changed)

`SavedGame` gains optional `opponent?: PlayerId`. `save` writes it. `load` reads it with `resolvePlayer`, so a missing or invalid value yields `uct-mcts` rather than an error. `SAVE_VERSION` stays 1.

### `spectator/SpectatorController.ts` (changed)

- New type `SpectatorPlayers = { black: PlayerId; white: PlayerId }`, default both `uct-mcts`.
- `start(config, players?)` validates the config as before and stores `players`. `restart()` reuses the stored `config` and `players` (Requirement 3.4).
- `requestAI` sends `player: this.players[snapshot.toMove]` (Requirement 3.5).
- The fallback notice names the player for the side to move, for example `Do Better Bob returned an unusable move.`
- New getter `getPlayers()`.

### `ui/GameUI.ts` and `main.ts` (changed)

- Setup form: a "Computer opponent" `<select name="gl-opponent">` with options `UCT MCTS` (selected) and `Do Better Bob`, shown only in `single` mode (extend `syncForm`, same pattern as `teamRow`). Two selects, "Black player" and "White player", shown only in `spectator` mode, both defaulting to `UCT MCTS`.
- `NewGameRequest` gains `opponent: PlayerId` and `spectatorPlayers: SpectatorPlayers`. `main.ts` passes `opponent` to `controller.startNew` and `spectatorPlayers` to `spectator.start`.
- `UIContext` gains `opponentName: string`. The thinking message becomes `${opponentName} is thinking...` and the clear-message check matches it. The single-player view also shows `Opponent: <name>` (Requirement 2.4). A small element in the side panel is enough.
- `SpectatorViewContext` gains `players: SpectatorPlayers`. The spectator box lines become `Black: <name>` and `White: <name>`, replacing the hard-coded `Black: Computer` and `White: Computer`. They are updated in `updateSpectator`. The spectator thinking message becomes `Black (UCT MCTS) is thinking...` so the regex in `updateSpectator` is widened to `^(Black|White)( \(.+\))? is thinking\.\.\.$`.
- `GameUI` takes names from `PLAYER_NAMES`. No string literal "Computer" remains in user-visible labels.

## Data Models

```ts
type PlayerId = 'uct-mcts' | 'do-better-bob';

interface AIRequest {
  state: GameState;
  budgetMs?: number;
  seed?: number;
  player?: PlayerId;      // new, optional
}
type AIResponse = { action: Action };            // unchanged

interface SpectatorPlayers { black: PlayerId; white: PlayerId }

interface SavedGame {                              // LocalStore
  state: GameState;
  mode: 'local' | 'single';
  humanTeam: Team;
  opponent?: PlayerId;                             // new, optional
}
```

The wire protocol in `@go-life/protocol` is not touched. The AI request travels only between the page and its Web Worker.

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Candidate points are exactly the empty neighbors of pieces

*For any* board that contains at least one piece, `bobCandidatePoints(board)` returns exactly the set of empty points that have at least one piece (of either team) among their eight surrounding points, with no duplicates.

**Validates: Requirements 4.1**

### Property 2: Own piece count raises the score by a constant amount

*For any* board size, enemy count and own counts `a < b` that fit on the board, `heuristicScore(b, e, N) > heuristicScore(a, e, N)`, and the difference equals `(b - a) * ownWeight(N)`, which does not depend on `e`.

**Validates: Requirements 6.1, 6.3, 10.3**

### Property 3: Fewer enemy pieces raise the score and the enemy weight

*For any* board size, own count and enemy counts `1 <= f < e <= N`, `heuristicScore(own, f, N) > heuristicScore(own, e, N)` and `enemyWeight(f, N) >= enemyWeight(e, N)`.

**Validates: Requirements 7.1, 7.2, 10.2**

### Property 4: Enemy weight stays below own weight

*For any* board size and enemy count `1 <= e <= N`, `enemyWeight(e, N) < ownWeight(N)`.

**Validates: Requirements 6.2, 7.3**

### Property 5: Zero enemy pieces dominate

*For any* board size, any own count `a` with `0 <= a <= N` and any board with `e >= 1` enemy pieces and own count `b` with `0 <= b <= N`, `heuristicScore(a, 0, N) > heuristicScore(b, e, N)`. For any terminal result, `WIN_SCORE` exceeds every heuristic score.

**Validates: Requirements 7.4, 8.4, 10.5**

### Property 6: Bob plays a highest-scoring candidate

*For any* reachable playing state and any rng, the action returned by `bobBestAction` is a candidate placement or a pass whose next state, scored independently from the engine result (board cells counted directly, ended games mapped to win/draw/loss), has a score equal to the maximum over all accepted candidate actions.

**Validates: Requirements 4.2, 4.3, 5.2, 5.3, 8.1, 8.2**

### Property 7: Bob returns an action the engine accepts

*For any* reachable game state with status `playing` and any rng, `applyAction(state, bobBestAction(state, { rng }))` is `ok`.

**Validates: Requirements 8.5, 10.1**

### Property 8: Bob is deterministic for a seed

*For any* reachable game state and seed, two calls to `bobBestAction` with `createRng(seed)` return equal actions.

**Validates: Requirements 8.3, 10.4**

### Property 9: Evaluation does not modify the state

*For any* reachable game state, a deep snapshot of the board, `toMove`, `turnNumber`, `consecutivePasses`, `history` and `positionKeys` taken before `bobBestAction` equals the same snapshot afterwards.

**Validates: Requirements 5.5**

## Error Handling

| Situation | Handling |
| --- | --- |
| `state.status !== 'playing'` | `bobBestAction` returns `pass`, same as `searchBestAction`. |
| Engine rejects a candidate (occupied cannot occur, but suicide and repetition can) | The candidate is skipped (Requirement 4.3). |
| Every candidate rejected | Return `pass` (Requirement 4.5). If the engine also rejects the pass, the controller fallback applies. |
| Exception inside Bob | `handleAIRequest` catches it and returns `pass`, as it does for UCT. |
| Unknown or missing `player` in a request | `resolvePlayer` returns `uct-mcts` (Requirement 9.5). |
| Worker timeout or unusable action | Existing controller and spectator fallback (random legal move, then pass). The notice names the player (Requirement 1.5). |
| Saved game with no or invalid `opponent` | Loads with `uct-mcts`. The save is not treated as corrupt. |
| Empty board | Single candidate: the empty point nearest the center (Requirement 4.4). |

## Testing Strategy

Property-based testing applies to the heuristic and to Bob's selection logic, which are pure functions over counts and engine states. It does not apply to the UI wiring, which uses example-based jsdom tests, or to the timing check, which is a single benchmark.

**Library:** `fast-check` (already a dev dependency of the client package), with `vitest`. Do not hand-roll generators for random numbers. Each property is one `fc.assert(fc.property(...))` with at least 100 runs (`{ numRuns: 100 }` or more). Each test carries a comment tag in the form `Feature: do-better-bob-ai, Property N: <title>`.

**Generators.**
- Board sizes: `fc.constantFrom(9, 13, 19)`. Counts: `own` and `e` drawn in `0..N` for properties 2 to 5.
- Reachable states (properties 1, 6 to 9): start from `newGame({ size: 9, lifeActivationTurn })` with `size` and `lifeActivationTurn` drawn from small ranges, then apply a random sequence of 0 to 40 actions chosen by a seeded rng from `legalMoves` and pass, skipping rejected ones. Boards for property 1 are random arrays of cells `0 | 1 | 2` on each size.

**Property tests (`ai/bob.test.ts`).** Properties 1 to 9 as written above. Property 6 uses an oracle that enumerates the same candidate actions through `applyAction` and counts cells without calling `heuristicScore` helpers that Bob uses internally for counting, so a counting bug in Bob would show.

**Example and edge-case unit tests.**
- Empty board returns the center on 9, 13 and 19 (Requirement 4.4).
- All candidates rejected returns `pass` (inject a stubbed apply function through an optional `apply` field on `BobOptions`, defaulting to `applyAction`) (Requirement 4.5).
- A constructed position where one placement captures the last enemy piece is chosen over other placements (Requirement 10.5).
- A constructed position where a pass wins (opponent just passed, Bob ahead on area score) returns the pass (Requirement 8.4).
- `handleAIRequest`: `player: 'do-better-bob'` returns an engine-accepted action. No `player`, `'uct-mcts'` and `'bogus'` produce the same action as `searchBestAction` for the same seed and an injected clock (Requirements 1.3, 9.1, 9.4, 9.5).
- `GameController` with a fake `AIClient`: the request carries the chosen player on every computer move, survives `undo`, the fallback notice names the player, and a never-resolving client triggers the timeout fallback (Requirements 1.5, 2.3, 2.5, 9.3).
- `SpectatorController` with a fake `AIClient`: all four player pairings route requests per side, and `restart()` keeps the players (Requirements 3.4, 3.5).
- `LocalStore`: round trip of `opponent`, and a save without `opponent` loads as `uct-mcts`.
- `GameUI` in jsdom: opponent select visible only in single mode and defaulting to UCT MCTS, per-side selects visible only in spectator mode and defaulting to UCT MCTS, labels and thinking messages use the names, and no visible "Computer" label remains (Requirements 1.2, 1.4, 2.1, 2.2, 2.4, 3.1 to 3.3).

**Integration/benchmark.** One timed test builds a dense mid-game 19x19 state (for example 150 moves from a seeded random game) and asserts `bobBestAction` returns within 500 ms. The existing `search.test.ts` continues to cover UCT behavior.
