# Design Document: AI vs AI Spectator

## Overview

Spectator_Mode lets the user watch the Computer_Player play both Black and White. The feature adds a new Client-side controller, `SpectatorController`, next to the existing `GameController`. It reuses the Game_Engine (`applyAction`, `legalMoves`, `newGame`, `scoreArea`, `serialize`/`parse`), the Web Worker AI client (`AIClient`, `createWorkerAI`, `searchBestAction`), the Renderer (`playTrace` with its `onDone` callback), and the Game_UI config form. No engine, protocol, or server change is needed.

Key decisions:

- **Separate controller instead of a new `GameMode` in `GameController`.** `GameController` saves to Local_Store in `commit()` and talks to `NetSender`. A separate class cannot write to either by construction, which makes Requirement 10 structural instead of a set of guards. `main.ts` keeps one `GameController` for local, single-player, and online play and adds one `SpectatorController`.
- **Pure core, thin shell.** Playback state, control visibility, the per-move view model, and the move-limit rule are pure functions in `spectatorModel.ts`. The controller wires them to timers, the AI worker, and the Renderer. This keeps most logic property-testable without a DOM.
- **Move cap for termination.** The engine does not bound game length in practice (see [Termination Analysis](#termination-analysis)). The controller ends the game with engine passes once a move cap is reached.

### Existing code reviewed

| Area | File | Relevant facts |
|---|---|---|
| Controller | `packages/client/src/controller/GameController.ts` | Owns `state`, `snapshots`, AI token (`aiToken`) for stale-response discard, `AIClient` seam, injectable `setTimer`/`clearTimer`/`rng`, fallback to random legal move or pass (`applyComputer`), `autoPass()` loop, `save()` to `LocalStore`. Emits `state`, `notice`, `thinking` events. |
| AI | `packages/client/src/ai/search.ts`, `ai.worker.ts` | `AIRequest { state, budgetMs, seed }`, `searchBestAction` is time-budgeted Monte Carlo, `DEFAULT_BUDGET_MS = 3000`. `createWorkerAI()` in `GameController.ts` answers FIFO and supports `terminate()`. |
| Render | `packages/client/src/render/renderer.ts`, `animation.ts` | `playTrace(before, next, trace, onDone?)` runs the Erase_Animation (250 ms) and honours `setReducedMotion`. `setState` cancels animation. |
| UI | `packages/client/src/ui/GameUI.ts`, `format.ts` | Radio group for mode (`local`, `single`, `online`), config form built from `FIELDS` with `parseConfigForm`, `resultView`, `rejectionMessage`. `update(state, ctx)` sets button state. The repetition rule select offers only positional superko. |
| Entry | `packages/client/src/main.ts` | Wires `GameController` events to `Renderer` and `GameUI`. Startup order: share link, stored online seat, `controller.restore()`. |

## Architecture

```mermaid
flowchart LR
    subgraph Client
        UI[GameUI] -- onNewGame mode=spectator / onSpectator* --> Main[main.ts]
        Main --> SC[SpectatorController]
        Main --> GC[GameController]
        SC -- events: state, notice, thinking, playback --> Main
        Main --> R[Renderer]
        Main --> UI
        SC -- request/terminate --> AI[AIClient: Web Worker]
        SC --> E[Game_Engine]
        GC --> LS[(LocalStore)]
        GC --> Net[NetClient]
    end
    SC -. never touches .-> LS
    SC -. never touches .-> Net
```

Move loop (Running):

```mermaid
sequenceDiagram
    participant SC as SpectatorController
    participant AI as AIClient (Worker)
    participant E as Engine
    participant R as Renderer
    SC->>SC: wait Move_Delay since previous move applied
    SC->>AI: request(state, budgetMs, seed)
    AI-->>SC: action (or timeout, error, bad action)
    SC->>E: applyAction(state, action) (fallback if illegal)
    E-->>SC: state, trace
    SC->>R: emit state + trace (playTrace)
    R-->>SC: animation done
    SC->>SC: schedule next request, or Finished
```

Main wiring rules in `main.ts`:

1. Starting a spectator game calls `net.close()`, `ui.setRoom(null)`, and `controller.suspend()` (cancels a pending single-player AI request without touching Local_Store), then `spectator.start(config)` (Req 10.2, 10.5, 10.6).
2. Starting any other mode calls `spectator.stop()` first.
3. The startup path is unchanged. A reload never restores a spectator game, so the menu shows and `controller.restore()` loads the earlier Local_Store record (Req 10.3).

## Components and Interfaces

### `spectatorModel.ts` (new, pure)

```ts
export type Playback = 'running' | 'paused' | 'finished';
export const MOVE_DELAYS_MS = [0, 250, 500, 1000, 2000] as const;
export type MoveDelay = (typeof MOVE_DELAYS_MS)[number];
export const DEFAULT_MOVE_DELAY_MS: MoveDelay = 500;

/** Move cap that guarantees termination in practice (see Termination Analysis). */
export function moveCap(size: GameConfig['size']): number; // 4 * size * size

export type PlaybackEvent = 'pause' | 'resume' | 'game-ended';
export function nextPlayback(p: Playback, e: PlaybackEvent): Playback;

export interface SpectatorControls {
  pause: boolean; resume: boolean; step: boolean;       // visible/enabled flags
  restart: boolean; newGame: boolean; stop: boolean;
  place: false; pass: false; resign: false; undo: false; // user play controls are always hidden
}
export function controlsFor(p: Playback, status: GameState['status']): SpectatorControls;

export interface MoveView {
  moveNumber: number;             // state.history.length
  lastMover: Team | null;         // null before the first move
  toMove: Team | null;            // null when ended
  lastPoint: Point | null;        // last placement point, null for pass
  passedTeam: Team | null;        // set when the last move was a pass
  stones: { black: number; white: number };
}
export function moveView(state: GameState): MoveView;

/** True when `state` must be ended by passes because the cap was reached. */
export function capReached(state: GameState): boolean; // history.length >= moveCap(size)

/** Picks the action to apply: AI action if legal, else random legal placement, else pass. */
export function chooseAction(state: GameState, ai: Action | null, rng: () => number): { action: Action; usedFallback: boolean };
```

`chooseAction` treats `resign`, `null`, and any action rejected by `applyAction` as unusable (Req 3.3). When `legalMoves(state)` is empty it returns `pass` (Req 3.4).

### `SpectatorController.ts` (new)

```ts
export type SpectatorEvent =
  | { type: 'state'; state: GameState; previous?: GameState; trace?: TurnTrace }
  | { type: 'notice'; message: string }
  | { type: 'thinking'; thinking: boolean }
  | { type: 'playback'; playback: Playback };

export interface SpectatorOptions {
  createAI?: () => AIClient;       // default createWorkerAI
  aiBudgetMs?: number;             // default 1000 (a spectator move should not dominate the delay)
  aiTimeoutMs?: number;            // default budget + 1500, as in GameController
  rng?: () => number;              // drives fallback moves and per-move AI seeds
  setTimer?; clearTimer?;          // injectable, as in GameController
  onEvent?: (e: SpectatorEvent) => void;
}

export class SpectatorController {
  start(config?: Partial<GameConfig>): void;   // validates, newGame, Running, Move_Delay kept (Req 2, 5.1, 7.5)
  restart(): void;                              // same config, Running, move 0 (Req 8.3, 8.4)
  stop(): void;                                 // cancels AI, clears timers, inactive (Req 8.1)
  pause(): void; resume(): void;                // Req 5
  step(): void;                                 // Req 6
  setMoveDelay(ms: MoveDelay): void;            // Req 7.3, 7.4
  /** Called by main.ts when the Renderer animation for the last state ends (Req 4.6). */
  animationDone(): void;
  isActive(): boolean; getState(): GameState; getPlayback(): Playback;
  getMoveDelay(): MoveDelay; isThinking(): boolean;
  dispose(): void;                              // Req 8.6
  // User play attempts are refused (Req 3.7)
  place(): SubmitResult; pass(): SubmitResult; resign(): SubmitResult;
}
```

Behaviour details:

- **Scheduling.** After each applied move the controller waits for both `animationDone()` and `Move_Delay`, whichever finishes last, then requests the next move. The delay is measured from the time the move was applied, so a search slower than the delay adds no extra wait (Req 7.6, 4.6). In reduced-motion mode `main.ts` calls `animationDone()` immediately because `Renderer` shows no animation.
- **Stale responses.** Every request carries a token, as in `GameController.aiToken`. `pause()`, `stop()`, `restart()`, and `dispose()` increment the token, so a late response is ignored and no move is applied (Req 5.4, 5.5). When a Step is in flight, `pause()` is a no-op because the controller is already Paused.
- **Step.** Allowed only when Paused and `status === 'playing'` and no Step is in flight. It issues one request, applies the move, and stays Paused. Extra calls while `stepping` is true are ignored (Req 6.3, 6.4).
- **Auto-pass.** When `legalMoves` is empty the controller applies `pass` without a worker request and emits the notice "Black has no legal move and passes." (Req 3.4). Each auto-pass counts as a move, uses the same `Move_Delay`, and goes through the same animation path, so a Step advances exactly one move.
- **Move cap.** Before each request, if `capReached(state)`, the controller emits the notice "Move limit reached. The game is scored now." and applies engine `pass` actions (at most two) until `status === 'ended'`.
- **Ending.** When `applyAction` yields `status: 'ended'`, the controller sets Playback to `finished` (Req 9.1, 6.5) and cancels timers.
- **Isolation.** The controller has no `LocalStore` or `NetSender` dependency (Req 10.1, 10.4).
- **AI seeds.** The controller sends `seed = floor(rng() * 2**32)` with each `AIRequest`, so tests that inject a deterministic `AIClient` and a seeded `rng` get a repeatable game (Req 11.2).
- **Config validation.** `start()` calls `validateConfig`. On errors it emits a notice naming each invalid field and does not start (Req 2.3). The `border` repetition rule is rejected here too, because `BorderRule.isViolation` throws in the engine. The UI does not offer it, so this only protects direct callers.

### `GameController` (small change)

Add `suspend(): void` that calls `cancelAI()` only. It does not change the state, mode, or Local_Store. `main.ts` calls it before starting a spectator game, so a pending single-player computer reply cannot apply during the spectator game.

### `GameUI` (changes)

- Add a fourth mode radio `spectator` labelled "Watch AI vs AI" and extend `UIMode` to include it (Req 1.1). For this mode `teamRow` and `onlineRow` are hidden and the config fieldset is shown (Req 1.2).
- `NewGameRequest.mode` may be `'spectator'`. Config parsing and error display reuse the existing `parseConfigForm` path (Req 2.1, 2.3).
- New callbacks in `UICallbacks`: `onSpectatorPause`, `onSpectatorResume`, `onSpectatorStep`, `onSpectatorDelay(ms)`, `onSpectatorStop`, `onSpectatorRestart`.
- New `spectatorBox` section with: Pause, Resume, Step, a Move_Delay `<select>` (0, 250, 500, 1000, 2000 ms), Stop, Restart, the labels "Black: Computer" and "White: Computer", and a status line from `moveView` (move number, last mover, next to move, stone counts, pass notice). It is shown only in spectator mode.
- New `GameUI.updateSpectator(state, view: SpectatorViewContext)` sets control visibility from `controlsFor(playback, state.status)`. In spectator mode `passBtn`, `resignBtn`, and `undoBtn` are hidden (Req 1.4). When finished it shows the move total, Restart, and New game, and hides Pause, Resume, and Step (Req 9.3 to 9.5). The result panel uses the existing `renderResult` (Req 9.2).
- The "New game" control at the end focuses the setup form with the spectator mode selected (Req 8.5). The Stop control reveals the mode menu (Req 8.2).
- The thinking text becomes "Black is thinking..." or "White is thinking..." in spectator mode (Req 3.6).

### `Renderer` (small change)

Add an optional `lastMove: Point | null` highlight drawn as a ring on the last placement. It is set via `setLastMove(point)` and cleared by `setState` when null (Req 4.4). Animation and reduced-motion behaviour are unchanged (Req 4.1, 4.2).

### `main.ts` (changes)

- Instantiate `SpectatorController` with an `onEvent` handler that mirrors `onControllerEvent`: `state` events call `renderer.playTrace(previous, state, trace, () => spectator.animationDone())` or `renderer.setState` followed by `animationDone()`. It also calls `renderer.setLastMove(moveView(state).lastPoint)` and `ui.updateSpectator(...)`.
- In `callbacks.onNewGame`, handle `req.mode === 'spectator'` per the wiring rules above.
- Route `renderer.onSelect` clicks to `controller.place` only when spectator mode is inactive, otherwise to `spectator.place()` which refuses (Req 3.7).
- On `pagehide`, call `spectator.dispose()` (Req 8.6).
- The `AIClient` Web Worker is created lazily per controller. `SpectatorController` owns its own worker so `stop()` and `dispose()` can terminate it without affecting single-player play.

## Data Models

```ts
interface SpectatorSession {
  config: GameConfig;        // validated, reused by restart()
  state: GameState;          // engine state, never persisted
  playback: Playback;
  moveDelayMs: MoveDelay;    // survives restart; held for the browser session in memory
  token: number;             // stale-response guard
  stepping: boolean;
  animating: boolean;        // true between a state event and animationDone()
  lastAppliedAt: number;     // timer clock time of the previous move
}
```

- `moveNumber` is `state.history.length`. `GameState.turnNumber` is not used because it starts at 1.
- `moveDelayMs` lives in a module-level variable, so it persists across games in the same page session (Req 7.5). It is not written to local storage.
- Playback transitions:

```mermaid
stateDiagram-v2
    [*] --> running : start / restart
    running --> paused : pause
    paused --> running : resume
    running --> finished : game-ended
    paused --> finished : game-ended (Step)
    finished --> running : restart
    finished --> [*] : stop / new game
```

## Termination Analysis

Requirement 11.3 asks that every Spectator_Game reaches Finished. I checked this against `packages/engine/src/turn.ts` and `repetition.ts`.

What the engine guarantees:

1. **Two passes end the game.** `applyAction` sets `consecutivePasses` to `previous + 1` on a pass and to 0 on a placement, and ends the game with `reason: 'passes'` at 2.
2. **Pass is always accepted.** `applyAction` performs no repetition or legality check for `pass`, so the controller can always pass while the game is `playing`.
3. **Placements are bounded by positional superko.** A placement is rejected when the resulting `positionKey` (board plus player to move) is already in `positionKeys`, and every resolved turn adds its key. There are at most `2 * 3^(size*size)` keys, so the number of placements is finite. Between two placements there can be at most one pass without the game ending, so the whole game is finite.
4. **`border` repetition rule.** `BorderRule.isViolation` throws, so it cannot be used. The UI offers only `positional-superko`, and `SpectatorController.start()` rejects `border`.

Conclusion: termination is guaranteed in theory, but the bound is about `3^81` for 9x9, which no browser session can reach. Life generations keep producing new positions, and the Monte Carlo search (`MAX_PLAYOUT_PLIES = 40`, candidate radius 2) has no incentive to pass, so a game can run for a very long time. Requirement 11.3 therefore requires a practical bound, and the design adds one.

**Move cap.** `moveCap(size) = 4 * size * size` (324 for 9x9, 676 for 13x13, 1444 for 19x19). When `history.length >= moveCap`, the controller applies engine `pass` actions until the game ends. At most two passes are needed, because the first pass is applied when `consecutivePasses` is 0 or 1. This choice has these properties:

- Every state still comes from `applyAction`, so Requirement 11.1 holds.
- The result is a normal `reason: 'passes'` result scored by `scoreArea`, so no new `GameResult.reason`, serializer change, or protocol change is needed, and the round trip in Requirement 11.4 holds.
- The final state shows the cap through its move total (Req 9.3) and a notice.
- The two cap passes run Life generations as any pass does. This matches the rules in `go-life-game` and is accepted as part of the cap.

Requirement 11.3 states this bound directly: every Spectator_Game reaches Finished within `moveCap + 2` moves, where `moveCap = 4 * size^2`.

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Initial state matches config

For any valid Game_Config, starting a Spectator_Game produces a state equal to `newGame(config)` with Playback `running`, Move_Number 0, and the Move_Delay of the previous game (500 ms for the first game of a session).

**Validates: Requirements 2.2, 5.1, 7.2, 7.5**

### Property 2: Invalid config is rejected

For any Game_Config with at least one out-of-range field, `start()` emits a notice naming each invalid field, creates no game, and leaves the previous state and Local_Store unchanged.

**Validates: Requirements 2.3**

### Property 3: Chosen action is always legal

For any playing state and any Computer_Player output (a legal action, an illegal placement, `resign`, `null`, or a timeout), `chooseAction` returns an action that `applyAction` accepts. The action is the AI action when that is legal, otherwise a random legal placement, otherwise `pass`.

**Validates: Requirements 3.2, 3.3**

### Property 4: No legal placement means pass with notice

For any playing state with no legal placement, the next applied move is `pass` and the controller emits a notice naming the Team to move.

**Validates: Requirements 3.4**

### Property 5: Request timing

For any Move_Delay and any AI latency, while Running the controller issues the next request only after the delay has elapsed since the previous move was applied and the animation has ended, and applies the move at `max(delay, latency)` after the previous move without extra waiting.

**Validates: Requirements 3.1, 4.6, 7.6**

### Property 6: User play actions are refused

For any `place`, `pass`, or `resign` call during a Spectator_Game, the controller returns a failure and the game state is unchanged.

**Validates: Requirements 3.7**

### Property 7: Move view is consistent with the state

For any reachable state, `moveView` reports `moveNumber` equal to the number of moves applied, `lastMover` and `toMove` as the Teams of the last and next moves, `lastPoint` equal to the last placement point or `null` with `passedTeam` set for a pass, and stone counts equal to the number of black and white cells on the board.

**Validates: Requirements 4.3, 4.4, 4.5, 9.3**

### Property 8: Control visibility follows Playback_State

For any Playback_State and game status, `controlsFor` hides Placement, Pass, Resign, and Undo; shows Pause only when Running, Resume only when Paused, enables Step only when Paused and playing, and shows Restart and New game when Finished while hiding Pause, Resume, and Step.

**Validates: Requirements 1.4, 5.6, 5.7, 6.1, 6.2, 9.4, 9.5**

### Property 9: Pause and resume round trip

For any Running game, `pause()` followed by `resume()` returns Playback to Running with the same game state, and while Paused no move is applied unless `step()` is called. Pause during an in-flight request discards the late response.

**Validates: Requirements 5.2, 5.3, 5.4, 5.5**

### Property 10: Step advances exactly one move

For any Paused playing game and any number of `step()` calls made while a Step is in flight, exactly one move is applied, Playback stays Paused, and the Move_Number increases by 1. When that move ends the game, Playback becomes Finished.

**Validates: Requirements 6.3, 6.4, 6.5**

### Property 11: Move_Delay change does not disturb the game

For any Playback_State and any allowed Move_Delay, `setMoveDelay` leaves the game state and Playback unchanged and the new delay governs the next request.

**Validates: Requirements 7.3, 7.4**

### Property 12: Restart resets to the same config

For any Spectator_Game at any point, `restart()` yields `newGame(config)` for the same config, Playback Running, Move_Number 0, and cancels any in-flight request.

**Validates: Requirements 8.3, 8.4**

### Property 13: Spectator games stay private

For any sequence of Spectator_Mode operations, the LocalStore `save` and `clear` methods are never called and `NetSender.sendAction` is never called, and an existing Local_Store record is unchanged.

**Validates: Requirements 10.1, 10.2, 10.4**

### Property 14: Every move comes from the engine

For any Spectator_Game, each emitted state equals the `applyAction` result for the preceding state and the applied action.

**Validates: Requirements 3.2, 11.1**

### Property 15: Determinism

For any seed, config, and deterministic `AIClient`, two Spectator_Games run with the same seeded `rng` produce identical action sequences.

**Validates: Requirements 11.2**

### Property 16: Every game terminates

For any seed, config, and AI behaviour (including an AI that never passes), the game reaches Finished within `moveCap(size) + 2` moves, and Playback becomes Finished when the engine reports `ended`.

**Validates: Requirements 9.1, 11.3**

### Property 17: Final state round trip

For any final game state, `parse(serialize(state))` yields an equivalent state (same board, config, history, result).

**Validates: Requirements 11.4**

## Error Handling

| Situation | Handling |
|---|---|
| AI returns `null`, `resign`, or an illegal action | `chooseAction` falls back to a random legal placement, else pass; notice "Computer returned an unusable move." (Req 3.3). |
| AI worker error or no response within `aiTimeoutMs` | Same fallback. The timeout timer matches `GameController`. |
| Worker cannot be created | The `createAI` call is wrapped in try/catch and treated as a failed request, so every move uses the fallback and the game still ends. |
| No legal placement | Auto-pass with a notice (Req 3.4). |
| Invalid config | Notice naming the fields; no game starts (Req 2.3). |
| Pause, stop, restart, or dispose during a request | The token increment discards the late reply. |
| Move cap reached | Notice, then engine passes until ended. |
| User clicks the board or sends a play action | `SubmitResult { ok: false, reason: 'spectator' }` and the existing rejection message path shows "Spectators cannot play." (add the string to `rejectionMessage`). |
| Engine throws unexpectedly | The controller stops scheduling, sets Playback to Finished, and emits a notice. |

## Testing Strategy

**Property-based testing applies** to the pure model and the controller driven by an injected `AIClient`, `rng`, and fake timers. All of these are in-memory and fast. UI rendering (DOM layout, canvas drawing, CSS) is covered by example and snapshot-style tests only.

Library: `fast-check` with Vitest (the repo already uses Vitest in `engine`, `protocol`, and `server`). Add both as devDependencies of `packages/client` and a `vitest.config.ts` there, following `packages/engine/vitest.config.ts`.

Property test rules:

- Each correctness property above is implemented by a single property-based test.
- Each test runs at least 100 iterations (`fc.assert(..., { numRuns: 100 })`). Property 16 and 15 use the 9x9 board and a stubbed AI to keep the run time low.
- Each test carries a tag comment in this format: `Feature: ai-vs-ai-spectator, Property N: <property text>`.
- Generators: valid and invalid `GameConfig` values, reachable game states built by applying random legal actions through `applyAction`, scripted `AIClient`s (legal, illegal, `resign`, `null`, never resolves), and arbitrary Playback_State and event sequences.
- Controller tests inject `setTimer`/`clearTimer`, `rng`, and `createAI` as `GameController` tests do, and call `animationDone()` directly.

Unit and example tests:

- UI examples for Requirements 1.1, 1.2, 1.5, 7.1, 8.2, 8.5, and 10.5 (mode radio, labels, delay options, stop returns to menu, no room box) with jsdom.
- Controller examples for Requirements 1.3, 3.6, 4.6, 6.5, 8.1, 8.6, and 10.6 (thinking events, termination of the AI client on dispose, `net.close()` called by `main.ts`).
- Renderer: `setLastMove` draws the highlight (canvas stub) and `playTrace` is called with `onDone` for Requirements 4.1 and 4.2.
- Reload example for Requirement 10.3: with a saved Local_Store record, start a spectator game, build a new `GameController`, call `restore()`, and expect the original record.
- Smoke test for Requirement 3.5: `SpectatorController` default `createAI` is `createWorkerAI`.
- Integration test: a full 9x9 game with the real `searchBestAction` at a small `budgetMs` (for example 20 ms) and the fake timers reaches Finished.
