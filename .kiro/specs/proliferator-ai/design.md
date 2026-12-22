# Design Document

## Overview

This feature adds a third computer player, "Proliferator", alongside the existing "UCT MCTS" and "Do Better Bob". Proliferator runs through the same player-identifier dispatch that `do-better-bob-ai` introduced: `PlayerId` gains a third member, `handleAIRequest` gains a third branch, and the setup screen, spectator panel, and saved-game round trip already generalize over `PLAYER_IDS` and `PLAYER_NAMES`, so most of the UI and persistence wiring is a data change rather than new logic.

Proliferator is a one-ply greedy player like Bob, and reuses Bob's infrastructure directly instead of re-implementing it:

- **Candidate points**: Proliferator calls `bobCandidatePoints` (exported from `ai/bob.ts`) unchanged. Requirement 5.1 asks for literally the same Candidate_Points as Bob, so Proliferator imports the function rather than duplicating the neighbor-scan logic.
- **Apply seam**: Proliferator takes the same optional `apply?: typeof applyAction` test seam as `BobOptions`, defaulting to the engine's `applyAction`.
- **Terminal scoring and tie-breaking**: Proliferator reuses Bob's `WIN_SCORE` / `LOSS_SCORE` / `DRAW_SCORE` constants and the same rng tie-break pattern (`options.rng`, uniform choice among the max-scoring actions). The only new logic is the non-terminal score: `Own_Pieces` count instead of Bob's own/enemy heuristic.

### Design decisions

| Decision | Choice | Rationale |
| --- | --- | --- |
| Where Proliferator lives | New `packages/client/src/ai/proliferator.ts`, pure and worker-free, same shape as `bob.ts` | Matches the existing split; testable in-process with an injected `rng` and `apply`. |
| Candidate points | Import and call `bobCandidatePoints` from `bob.ts`; no new candidate-point function | Requirement 5.1 explicitly requires the same Candidate_Points as Bob. Importing avoids drift between two copies of the same neighbor scan. |
| Score for a non-terminal Next_State | `Own_Pieces` count on `next.board`, nothing else | Requirement 7.1-7.3: enemy count must have zero effect, own count must strictly increase the score. A raw count trivially satisfies both. |
| Score for a terminal Next_State | Reuse Bob's `scoreState` outcome branch: `WIN_SCORE` / `DRAW_SCORE` / `LOSS_SCORE` | Requirement 7.4-7.6 requires "the same win, loss and draw ranking as Bob" and that a win ranks above every non-terminal score and a loss below every non-terminal score. Bob's constants (±1,000,000,000) already dominate any own-piece count (0..361 on 19x19), so reusing them satisfies the ranking for free without new magic numbers. |
| Player identity | Extend `PlayerId` to `'uct-mcts' \| 'do-better-bob' \| 'proliferator'` in `players.ts`; append to `PLAYER_IDS` and `PLAYER_NAMES` | One new union member and two new entries. `resolvePlayer` and `isPlayerId` need no code change, only the wider type and tables (Requirement 1.3-1.5). |
| Dispatch | Add one branch to `handleAIRequest` in `search.ts` | Same pattern as the existing Bob branch; keeps a single dispatch point. |
| Tie-breaking and apply seam | Identical shape to `BobOptions`: `{ rng: Rng; apply?: typeof applyAction }` | Requirement 8.2-8.3 ask for the same injected-random tie-break Bob already has; reusing the shape lets tests reuse patterns from `bob.test.ts`. |
| No separate Life-generation step | Proliferator reads `Own_Pieces` directly off the `Next_State` board returned by `applyAction`, which already includes the Life generation and follow-up captures | Requirement 6.1-6.2: `applyAction` performs placement, Go capture, the Life generation, and the post-Life capture in one call (confirmed by `bob.ts`'s identical use), so no extra step is needed. |

## Architecture

```mermaid
flowchart LR
  UI[GameUI setup form] -->|NewGameRequest: opponent, spectatorPlayers incl. proliferator| Main[main.ts]
  Main --> GC[GameController]
  Main --> SC[SpectatorController]
  GC -->|AIRequest + player| AIC[AIClient / Worker]
  SC -->|AIRequest + player per side| AIC
  AIC --> W[ai.worker.ts]
  W --> H[handleAIRequest]
  H -->|do-better-bob| B[bobBestAction]
  H -->|proliferator| P[proliferatorBestAction]
  H -->|uct-mcts or unknown| S[searchBestAction]
  P -->|bobCandidatePoints| Bob[ai/bob.ts]
  B --> E[engine applyAction]
  P --> E
  S --> E
```

Turn flow for Proliferator:

```mermaid
sequenceDiagram
  participant C as Controller
  participant H as handleAIRequest
  participant P as proliferatorBestAction
  participant E as Engine
  C->>H: AIRequest{state, seed, player: proliferator}
  H->>P: state, createRng(seed)
  P->>P: bobCandidatePoints(board)
  loop each candidate placement and pass
    P->>E: applyAction(state, action)
    E-->>P: ok(next state, after capture + Life + capture) or rejected
    P->>P: proliferationScore(next, me)
  end
  P-->>H: random choice among max-score actions
  H-->>C: AIResponse{action}
  C->>E: applyAction (existing fallback if unusable)
```

## Components and Interfaces

### `ai/players.ts` (changed)

```ts
export type PlayerId = 'uct-mcts' | 'do-better-bob' | 'proliferator';
export const PLAYER_IDS: readonly PlayerId[] = ['uct-mcts', 'do-better-bob', 'proliferator'];
export const DEFAULT_PLAYER: PlayerId = 'uct-mcts'; // unchanged
export const PLAYER_NAMES: Record<PlayerId, string> = {
  'uct-mcts': 'UCT MCTS',
  'do-better-bob': 'Do Better Bob',
  proliferator: 'Proliferator',
};
// isPlayerId and resolvePlayer: no code change, they already operate generically over PLAYER_IDS.
```

Appending to `PLAYER_IDS` after the existing two entries satisfies Requirement 1.3 (listed after "UCT MCTS" and "Do Better Bob" wherever `PLAYER_IDS` drives option order, which `GameUI.ts` already does for every `<select>`).

### `ai/bob.ts` (changed: export only)

`bobCandidatePoints` is already exported. No behavior change; `proliferator.ts` imports it.

### `ai/proliferator.ts` (new)

```ts
import { applyAction } from '@go-life/engine';
import type { Action, GameState, Team } from '@go-life/engine';
import { bobCandidatePoints, DRAW_SCORE, LOSS_SCORE, WIN_SCORE } from './bob';
import type { Rng } from './search';

export interface ProliferatorOptions {
  rng: Rng;
  /** Test seam. Defaults to the engine's applyAction. */
  apply?: typeof applyAction;
}

/**
 * Score of a state reached after Proliferator moved, from `me`'s point of view.
 * Ended games use Bob's win/draw/loss convention; otherwise the score is the
 * raw Own_Pieces count, so Enemy_Pieces never affects it.
 */
export function proliferationScore(next: Pick<GameState, 'board' | 'status' | 'result'>, me: Team): number;

export function proliferatorBestAction(state: GameState, options: ProliferatorOptions): Action;
```

**Score.** `proliferationScore` mirrors the structure of `scoreState` in `bob.ts` but replaces the heuristic branch:

```
if next.status === 'ended':
  winner = next.result?.winner
  return winner undefined/draw -> DRAW_SCORE, winner === me -> WIN_SCORE, else LOSS_SCORE
else:
  mine = me === 'black' ? 1 : 2
  return count of cells on next.board equal to mine
```

`DRAW_SCORE`, `WIN_SCORE`, `LOSS_SCORE` are imported from `bob.ts` and used unchanged, which is what makes a win rank above every reachable own-piece count (at most `size * size`, far below `WIN_SCORE`) and a loss rank below every reachable own-piece count (at least `0`, far above `LOSS_SCORE`).

**Selection (`proliferatorBestAction`).** Identical control flow to `bobBestAction`, with `proliferationScore` in place of `scoreState`:

1. If `state.status !== 'playing'`, return `pass` (Requirement 8.5).
2. `me = state.toMove`. Build actions: one `place` per point from `bobCandidatePoints(state.board)` in ascending order, then `pass` (Requirement 5.1-5.2).
3. For each action call `apply(state, action)` (`apply` defaults to `applyAction`). Skip rejected results (Requirement 5.3). Compute `proliferationScore(result.state, me)`.
4. Track the maximum score and the list of actions reaching it.
5. If no action was accepted, return `pass` (Requirement 5.5). If the list has one entry, return it. Otherwise return `list[floor(rng() * list.length)]`, clamped to the last index (Requirement 8.1-8.2).

The current `state` is never written to: `applyAction` returns a new state object, and `proliferator.ts` only reads from `state` and `next` (Requirement 6.3).

**Empty board.** `bobCandidatePoints` already returns a single point (the empty point nearest the center) when the board has no pieces, which satisfies Requirement 5.4 by reuse.

**Cost.** Same order of work as Bob: at most `N` placements plus a pass, each one `applyAction` call, well within the 500 ms target on 19x19 (Requirement 9.2), verified by a timed test.

### `ai/search.ts` (changed)

- No change to `AIRequest`'s shape (it already carries `player?: PlayerId`, and `PlayerId` now has a third member).
- `handleAIRequest` gains a branch:

```ts
const player = resolvePlayer(req.player);
if (player === 'do-better-bob') return { action: bobBestAction(req.state, { rng: createRng(seed) }) };
if (player === 'proliferator') return { action: proliferatorBestAction(req.state, { rng: createRng(seed) }) };
return { action: searchBestAction(req.state, options) };
```

The existing `try/catch` that returns `pass` on any exception is untouched and now also covers Proliferator (Requirement 9.4-9.6).

### `ai/index.ts` (changed)

Adds `export * from './proliferator'`.

### `controller/GameController.ts`, `controller/LocalStore.ts`, `spectator/SpectatorController.ts`

No code changes. All three already thread `PlayerId` values generically:

- `GameController.opponent` is stored and sent as `player: this.opponent` without branching on which id it is (Requirement 2.3-2.5 follow from the existing generic behavior once `'proliferator'` is a valid `PlayerId`).
- `LocalStore.SavedGame.opponent` is read with `resolvePlayer(d.opponent)`, so `"proliferator"` round-trips and an unknown string still falls back to `uct-mcts` (Requirement 4.1-4.4).
- `SpectatorController.players` is a `{ black: PlayerId; white: PlayerId }` record sent as `player: this.players[snapshot.toMove]` without branching (Requirement 3.1-3.5).

This is the reuse the requirements document asks for: the only new runtime behavior is `proliferator.ts` and the one dispatch branch; everything else becomes correct automatically because it was written generically over `PlayerId` in the prior feature.

### `ui/GameUI.ts` and `main.ts`

No structural changes. `playerSelect` already iterates `PLAYER_IDS` to build `<option>` elements for the opponent select and the two spectator selects, so Proliferator appears as a third option in all three, in list order, as soon as `PLAYER_IDS` includes it (Requirement 2.1, 3.1). `PLAYER_NAMES[id]` already drives every label (thinking message, opponent name, spectator "Black:"/"White:" lines), so `"Proliferator"` appears wherever those are rendered without template changes (Requirement 1.2, 2.4, 3.3).

## Data Models

```ts
type PlayerId = 'uct-mcts' | 'do-better-bob' | 'proliferator'; // changed: one new member

interface ProliferatorOptions {
  rng: Rng;
  apply?: typeof applyAction;
}
```

`AIRequest`, `AIResponse`, `SpectatorPlayers`, and `SavedGame` are unchanged in shape; they already carry `PlayerId`, which now has a third valid value. The wire protocol in `@go-life/protocol` is not touched.

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Proliferator's candidates equal Bob's candidates

*For any* board, the candidate points used by `proliferatorBestAction` are exactly `bobCandidatePoints(board)`, in the same order.

**Validates: Requirements 5.1**

### Property 2: Proliferation_Score equals the Own_Pieces count, independent of Enemy_Pieces, monotone in Own_Pieces

*For any* non-ended board, `proliferationScore` equals the number of cells equal to `me`'s color on that board. Consequently, for any two boards with the same Own_Pieces count and different Enemy_Pieces counts, the scores are equal; and for any two boards with the same Enemy_Pieces count and own counts `a < b`, `proliferationScore(b) > proliferationScore(a)`.

**Validates: Requirements 7.1, 7.2, 7.3, 10.2, 10.3**

### Property 3: Terminal Next_States rank by Bob's win/draw/loss convention, above or below every non-terminal score

*For any* ended Next_State, `proliferationScore` equals `WIN_SCORE`, `DRAW_SCORE`, or `LOSS_SCORE` exactly as `scoreState` would for the same result; `WIN_SCORE` exceeds `proliferationScore` of every reachable non-ended board, and `LOSS_SCORE` is less than `proliferationScore` of every reachable non-ended board.

**Validates: Requirements 7.4, 7.5, 7.6**

### Property 4: Proliferator plays a highest-scoring accepted candidate

*For any* reachable playing state and any rng, the action returned by `proliferatorBestAction` is a candidate placement or a pass whose Next_State, scored independently from the engine result (own cells counted directly, ended games mapped to win/draw/loss), has a score equal to the maximum over all accepted Candidate_Actions; rejected Candidate_Actions never affect this maximum.

**Validates: Requirements 5.2, 5.3, 6.1, 6.2, 8.1, 8.4, 10.1**

### Property 5: Proliferator is deterministic for a seed

*For any* reachable game state and seed, two calls to `proliferatorBestAction` with `createRng(seed)` return equal actions.

**Validates: Requirements 8.3, 10.4**

### Property 6: Evaluation does not modify the state

*For any* reachable game state, a deep snapshot of the board, `toMove`, `turnNumber`, `consecutivePasses`, `history` and `positionKeys` taken before `proliferatorBestAction` equals the same snapshot afterward.

**Validates: Requirements 6.3**

### Property 7: Player identifier resolution

*For any* value, `resolvePlayer` returns that value unchanged when it is one of `'uct-mcts'`, `'do-better-bob'`, or `'proliferator'`, and returns `'uct-mcts'` for every other value (including other strings, `undefined`, numbers, and objects).

**Validates: Requirements 1.4, 1.5, 9.5, 10.5**

## Error Handling

| Situation | Handling |
| --- | --- |
| `state.status !== 'playing'` | `proliferatorBestAction` returns `pass`, same as `bobBestAction` and `searchBestAction`. |
| Engine rejects a candidate (suicide, repetition) | The candidate is skipped (Requirement 5.3). |
| Every candidate rejected | Return `pass` (Requirement 5.5). If the engine also rejects the pass, the existing controller/spectator fallback applies. |
| Exception inside Proliferator | `handleAIRequest`'s existing `try/catch` returns `pass`, as it does for the other two players. |
| Unknown or missing `player` in a request | `resolvePlayer` returns `'uct-mcts'` (Requirement 9.5). |
| Worker timeout or unusable action | Existing controller and spectator fallback (random legal move, then pass); the notice names `PLAYER_NAMES['proliferator']` when applicable. |
| Saved game with no or invalid `opponent` | Loads as `'uct-mcts'` via the existing `resolvePlayer` call in `LocalStore.load`; unaffected by this feature. |
| Saved game recording `"proliferator"` | Loads with `opponent: 'proliferator'`, used for the corresponding side (Requirement 4.1-4.2). |
| Empty board | Single candidate: the empty point nearest the center, via the reused `bobCandidatePoints` (Requirement 5.4). |

## Testing Strategy

Property-based testing applies to `proliferationScore` and to Proliferator's selection logic, which are pure functions over counts and engine states, mirroring the approach already used for Bob. It does not apply to the UI wiring (option lists, labels, saved-game round trip, dispatch table), which is example-based and largely a regression check that the existing generic `PlayerId` plumbing still works with a third value.

**Library:** `fast-check`, with `vitest`, matching `bob.test.ts`. Each property is one `fc.assert(fc.property(...))` with at least 100 runs (`{ numRuns: 100 }` or more). Each test carries a comment tag in the form `Feature: proliferator-ai, Property N: <title>`.

**Generators.**
- Board sizes: `fc.constantFrom(9, 13, 19)`. Own/enemy counts for Property 2 drawn in `0..N` with the constraint needed for each comparison (equal own/different enemy; equal enemy/different own).
- Reachable states (Properties 1, 4, 5, 6): start from `newGame({ size, lifeActivationTurn })` with small ranges for `size` and `lifeActivationTurn`, then apply a random sequence of 0 to 40 actions chosen by a seeded rng from `legalMoves` and pass, skipping rejected ones — the same construction `bob.test.ts` already uses, reusable as a shared test helper if convenient.
- Terminal boards (Property 3): reachable states filtered to `status === 'ended'`, plus constructed double-pass endings, each combined with a generated non-ended board of the same size for the ranking comparison.

**Property tests (`ai/proliferator.test.ts`).** Properties 1 to 7 as written above. Property 4's oracle counts own cells directly on the engine's result board and independently maps ended results to win/draw/loss, rather than calling `proliferationScore` itself, so a bug inside `proliferationScore` would show up as a mismatch.

**Example and edge-case unit tests.**
- Empty board returns the center on 9, 13, and 19 (Requirement 5.4; reuses the same expectation as Bob's existing test since both use `bobCandidatePoints`).
- All candidates rejected returns `pass` (inject a stubbed `apply` via `ProliferatorOptions.apply`) (Requirement 5.5).
- A constructed position where one placement increases Own_Pieces more than any other is chosen over placements that increase it less, even when that placement leaves more Enemy_Pieces on the board than an alternative (directly demonstrates Requirement 7.2's enemy-independence in one concrete scenario).
- A constructed position where a pass wins returns the pass, and a constructed position where the only alternative to passing is a loss still prefers a non-losing candidate when one exists (Requirement 7.5-7.6).
- `handleAIRequest`: `player: 'proliferator'` returns an engine-accepted action; `player: 'uct-mcts'`, `'do-better-bob'`, and `'bogus'` continue to produce the same action as before this feature for the same seed and an injected clock (Requirements 9.4-9.6).
- `players.ts`: `PLAYER_IDS` lists `'proliferator'` last, `PLAYER_NAMES.proliferator === 'Proliferator'`, `isPlayerId('proliferator') === true` (Requirements 1.1-1.3).
- `GameController` with a fake `AIClient`: starting a single-player game with `opponent: 'proliferator'` sends that id on every computer-move request, survives `undo`, and the unusable-move notice names "Proliferator" (Requirements 2.3-2.5).
- `SpectatorController` with a fake `AIClient`: a pairing that includes `'proliferator'` on one or both sides routes requests per side, and `restart()` keeps the players (Requirements 3.4-3.5).
- `LocalStore`: round trip of `opponent: 'proliferator'`; a save with an unknown opponent string still loads as `'uct-mcts'` (Requirements 4.1-4.4).
- `GameUI` in jsdom: the opponent select and both spectator selects list "Proliferator" as a third option after "UCT MCTS" and "Do Better Bob", and selecting it updates the relevant label/thinking text (Requirements 1.2, 1.3, 2.1, 3.1, 3.3).

**Integration/benchmark.** One timed test builds a dense mid-game 19x19 state (reusing the construction from Bob's benchmark test, or sharing a helper) and asserts `proliferatorBestAction` returns within 500 ms (Requirement 9.2).
