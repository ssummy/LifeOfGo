# Implementation Plan: AI vs AI Spectator

## Overview

Implementation is in TypeScript inside `packages/client`, with no engine, protocol, or server change. The pure `spectatorModel.ts` is built first, then the small `GameController.suspend()` and `Renderer.setLastMove` changes, then `SpectatorController`, then the `GameUI` changes, and last the `main.ts` wiring. Tests use Vitest and fast-check. Each property test runs at least 100 iterations and carries the tag `Feature: ai-vs-ai-spectator, Property N: <text>`. New files are under `packages/client/src/spectator/` unless stated otherwise.

## Tasks

- [x] 1. Set up client test infrastructure
  - Add `vitest` and `fast-check` as devDependencies of `packages/client/package.json`
  - Create `packages/client/vitest.config.ts` following `packages/engine/vitest.config.ts`, with jsdom available for UI example tests
  - Confirm `npm test` in `packages/client` runs and `typecheck` still passes
  - _Requirements: 11.1, 11.2, 11.3, 11.4_

- [x] 2. Implement the pure spectator model
  - [x] 2.1 Implement `spectatorModel.ts`
    - Export `Playback`, `MOVE_DELAYS_MS`, `MoveDelay`, `DEFAULT_MOVE_DELAY_MS` (500), `moveCap` (4 * size * size), `nextPlayback`, `controlsFor`, `moveView`, `capReached`, and `chooseAction`
    - `chooseAction` treats `null`, `resign`, and actions rejected by `applyAction` as unusable, then falls back to a random legal placement, then `pass`
    - Export `index.ts` for the `spectator` folder
    - _Requirements: 1.4, 3.2, 3.3, 3.4, 4.3, 4.4, 4.5, 5.6, 5.7, 6.1, 6.2, 7.1, 7.2, 9.3, 9.4, 9.5, 11.3_

  - [ ]* 2.2 Write property test for `chooseAction` in `chooseAction.property.test.ts`
    - **Property 3: Chosen action is always legal**
    - **Validates: Requirements 3.2, 3.3**

  - [ ]* 2.3 Write property test for `moveView` in `moveView.property.test.ts`
    - **Property 7: Move view is consistent with the state**
    - **Validates: Requirements 4.3, 4.4, 4.5, 9.3**

  - [ ]* 2.4 Write property test for `controlsFor` in `controlsFor.property.test.ts`
    - **Property 8: Control visibility follows Playback_State**
    - **Validates: Requirements 1.4, 5.6, 5.7, 6.1, 6.2, 9.4, 9.5**

- [x] 3. Add `GameController.suspend()`
  - [x] 3.1 Implement `suspend()` in `packages/client/src/controller/GameController.ts`
    - Call `cancelAI()` only, with no change to state, mode, or Local_Store
    - _Requirements: 10.2, 10.6_

  - [ ]* 3.2 Write unit test for `suspend()`
    - A pending single-player AI reply is discarded and the state and Local_Store record stay unchanged
    - _Requirements: 10.2_

- [x] 4. Add the last-move highlight to the Renderer
  - [x] 4.1 Implement `setLastMove(point | null)` in `packages/client/src/render/renderer.ts`
    - Draw a ring on the last placement point and clear it when `null`
    - Leave animation and reduced-motion behaviour unchanged
    - _Requirements: 4.1, 4.2, 4.4_

  - [ ]* 4.2 Write unit tests for the Renderer change
    - `setLastMove` draws and clears the highlight on a canvas stub, and `playTrace` still calls `onDone`
    - _Requirements: 4.1, 4.2, 4.4_

- [x] 5. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 6. Implement `SpectatorController`
  - [x] 6.1 Implement lifecycle in `SpectatorController.ts`
    - Define `SpectatorEvent`, `SpectatorOptions`, and the class with injectable `createAI`, `rng`, `setTimer`, `clearTimer`, and `onEvent`; no `LocalStore` or `NetSender` dependency
    - `start(config)` validates with `validateConfig`, rejects the `border` repetition rule, emits a notice naming each invalid field, creates `newGame(config)`, sets Running, and keeps the module-level Move_Delay (default 500 ms)
    - `restart()`, `stop()`, `dispose()`, `setMoveDelay()`, and getters; token increment cancels in-flight requests and `dispose()` terminates the worker
    - _Requirements: 2.1, 2.2, 2.3, 5.1, 7.2, 7.3, 7.4, 7.5, 8.1, 8.3, 8.4, 8.6, 10.1, 10.4_

  - [ ]* 6.2 Write property tests for lifecycle in `lifecycle.property.test.ts`
    - **Property 1: Initial state matches config**
    - **Validates: Requirements 2.2, 5.1, 7.2, 7.5**
    - **Property 2: Invalid config is rejected**
    - **Validates: Requirements 2.3**
    - **Property 12: Restart resets to the same config**
    - **Validates: Requirements 8.3, 8.4**

  - [x] 6.3 Implement the move loop in `SpectatorController.ts`
    - Schedule each request after both `animationDone()` and Move_Delay measured from the previous move, send a per-move seed from `rng`, and use a timeout timer with the budget plus 1500 ms
    - Apply `chooseAction` results through `applyAction`, with the notice "Computer returned an unusable move." on fallback, and wrap worker creation in try/catch
    - Auto-pass without a worker request when no legal placement exists, with a notice naming the Team
    - When `capReached(state)`, emit the move-limit notice and apply engine passes until ended
    - Set Playback to Finished when the game ends, emit `thinking` events, and stop scheduling with a notice if the engine throws
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 4.6, 7.6, 9.1, 11.1, 11.2, 11.3_

  - [ ]* 6.4 Write property tests for the move loop in `moveLoop.property.test.ts`
    - **Property 4: No legal placement means pass with notice**
    - **Validates: Requirements 3.4**
    - **Property 5: Request timing**
    - **Validates: Requirements 3.1, 4.6, 7.6**
    - **Property 14: Every move comes from the engine**
    - **Validates: Requirements 3.2, 11.1**
    - **Property 16: Every game terminates**
    - **Validates: Requirements 9.1, 11.3**

  - [x] 6.5 Implement pause, resume, step, and refused play actions in `SpectatorController.ts`
    - `pause()` and `resume()` change Playback and discard late responses via the token
    - `step()` is allowed only when Paused and playing, ignores calls while `stepping`, applies one move, stays Paused, and moves to Finished when the game ends
    - `place()`, `pass()`, and `resign()` return `{ ok: false, reason: 'spectator' }` and leave the state unchanged
    - _Requirements: 3.7, 5.2, 5.3, 5.4, 5.5, 6.3, 6.4, 6.5_

  - [ ]* 6.6 Write property tests for playback control in `playback.property.test.ts`
    - **Property 6: User play actions are refused**
    - **Validates: Requirements 3.7**
    - **Property 9: Pause and resume round trip**
    - **Validates: Requirements 5.2, 5.3, 5.4, 5.5**
    - **Property 10: Step advances exactly one move**
    - **Validates: Requirements 6.3, 6.4, 6.5**
    - **Property 11: Move_Delay change does not disturb the game**
    - **Validates: Requirements 7.3, 7.4**

  - [ ]* 6.7 Write property tests for isolation, determinism, and round trip in `integrity.property.test.ts`
    - **Property 13: Spectator games stay private**
    - **Validates: Requirements 10.1, 10.2, 10.4**
    - **Property 15: Determinism**
    - **Validates: Requirements 11.2**
    - **Property 17: Final state round trip**
    - **Validates: Requirements 11.4**

- [x] 7. Update `GameUI` for spectator mode
  - [x] 7.1 Add the spectator mode option in `packages/client/src/ui/GameUI.ts`
    - Add the "Watch AI vs AI" radio and extend `UIMode` and `NewGameRequest.mode` with `spectator`
    - For this mode hide `teamRow` and `onlineRow`, show the config fieldset, and reuse `parseConfigForm` and its error display
    - Add the string "Spectators cannot play." to `rejectionMessage` in `format.ts`
    - _Requirements: 1.1, 1.2, 2.1, 2.3, 10.5_

  - [x] 7.2 Add the spectator controls and status in `GameUI.ts`
    - Add the `onSpectatorPause`, `onSpectatorResume`, `onSpectatorStep`, `onSpectatorDelay`, `onSpectatorStop`, and `onSpectatorRestart` callbacks
    - Add `spectatorBox` with Pause, Resume, Step, a Move_Delay select (0, 250, 500, 1000, 2000 ms), Stop, Restart, the labels "Black: Computer" and "White: Computer", and a status line built from `moveView`
    - Add `updateSpectator(state, ctx)` driven by `controlsFor`, hide Pass, Resign, and Undo, show the result panel with `renderResult` and the move total when finished, and show "Black is thinking..." or "White is thinking..."
    - Stop reveals the mode menu, and the "New game" control focuses the setup form with spectator mode selected
    - _Requirements: 1.4, 1.5, 3.6, 4.3, 4.4, 4.5, 5.6, 5.7, 6.1, 6.2, 7.1, 8.2, 8.5, 9.2, 9.3, 9.4, 9.5, 10.5_

  - [ ]* 7.3 Write UI example tests in `GameUI.spectator.test.ts`
    - Mode radio, config form, labels, delay options, hidden play controls, finished state controls, stop returning to the menu, and no room box
    - _Requirements: 1.1, 1.2, 1.4, 1.5, 7.1, 8.2, 8.5, 9.4, 9.5, 10.5_

- [x] 8. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 9. Wire spectator mode in `main.ts`
  - [x] 9.1 Wire `SpectatorController` in `packages/client/src/main.ts`
    - Create the controller with an `onEvent` handler: `state` events call `renderer.playTrace(previous, state, trace, () => spectator.animationDone())` or `renderer.setState` then `animationDone()` when reduced motion is on, then `renderer.setLastMove(moveView(state).lastPoint)` and `ui.updateSpectator(...)`
    - In `onNewGame` for `spectator`, call `net.close()`, `ui.setRoom(null)`, `controller.suspend()`, then `spectator.start(config)`; for every other mode call `spectator.stop()` first
    - Route the six spectator callbacks to the controller and route `renderer.onSelect` to `spectator.place()` while spectator mode is active
    - Call `spectator.dispose()` on `pagehide`, and leave the startup order unchanged so a reload shows the menu and `controller.restore()` loads the earlier record
    - _Requirements: 1.3, 3.7, 4.1, 4.2, 4.6, 8.1, 8.2, 8.6, 10.2, 10.3, 10.5, 10.6_

  - [ ]* 9.2 Write integration and reload tests in `spectator.integration.test.ts`
    - Reload example: with a saved Local_Store record, start a spectator game, build a new `GameController`, call `restore()`, and expect the original record
    - Smoke test that the default `createAI` is `createWorkerAI`
    - Full 9x9 game with the real `searchBestAction` at a small `budgetMs` and fake timers reaches Finished
    - _Requirements: 3.5, 10.3, 11.3_

- [x] 10. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties
- Unit tests validate specific examples and edge cases

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1"] },
    { "id": 1, "tasks": ["2.1", "3.1", "4.1"] },
    { "id": 2, "tasks": ["2.2", "2.3", "2.4", "3.2", "4.2"] },
    { "id": 3, "tasks": ["5"] },
    { "id": 4, "tasks": ["6.1", "7.1"] },
    { "id": 5, "tasks": ["6.2", "6.3", "7.2"] },
    { "id": 6, "tasks": ["6.4", "6.5", "7.3"] },
    { "id": 7, "tasks": ["6.6", "6.7"] },
    { "id": 8, "tasks": ["8"] },
    { "id": 9, "tasks": ["9.1"] },
    { "id": 10, "tasks": ["9.2"] },
    { "id": 11, "tasks": ["10"] }
  ]
}
```
