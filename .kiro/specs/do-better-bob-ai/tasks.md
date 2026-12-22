# Implementation Plan: Do Better Bob AI

## Overview

The design uses TypeScript, so all tasks use TypeScript with vitest and fast-check. Work proceeds bottom-up: player identity, Bob's pure algorithm, worker dispatch, controller and persistence changes, spectator changes, then UI and wiring. Each step is integrated before the next begins.

## Tasks

- [x] 1. Add player identity module
  - Create `packages/client/src/ai/players.ts` with `PlayerId`, `PLAYER_IDS`, `DEFAULT_PLAYER`, `PLAYER_NAMES`, `isPlayerId`, `resolvePlayer`
  - Export it from `packages/client/src/ai/index.ts`
  - _Requirements: 1.1, 9.4, 9.5_

- [x] 2. Implement Do Better Bob
  - [x] 2.1 Implement `packages/client/src/ai/bob.ts`
    - Add constants, `bobCandidatePoints`, `ownWeight`, `enemyWeight`, `heuristicScore`, `scoreState`, `bobBestAction` with the `apply` test seam in `BobOptions`
    - Export it from `packages/client/src/ai/index.ts`
    - Import only types from `search.ts` to avoid a runtime cycle
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 5.1, 5.2, 5.3, 5.4, 5.5, 6.1, 6.2, 6.3, 7.1, 7.2, 7.3, 7.4, 8.1, 8.2, 8.3, 8.4, 8.5_

  - [ ]* 2.2 Write property test for candidate points
    - **Property 1: Candidate points are exactly the empty neighbors of pieces**
    - **Validates: Requirements 4.1**

  - [ ]* 2.3 Write property test for own piece weight
    - **Property 2: Own piece count raises the score by a constant amount**
    - **Validates: Requirements 6.1, 6.3, 10.3**

  - [ ]* 2.4 Write property test for enemy piece weight
    - **Property 3: Fewer enemy pieces raise the score and the enemy weight**
    - **Validates: Requirements 7.1, 7.2, 10.2**

  - [ ]* 2.5 Write property test for weight ordering
    - **Property 4: Enemy weight stays below own weight**
    - **Validates: Requirements 6.2, 7.3**

  - [ ]* 2.6 Write property test for zero-enemy dominance
    - **Property 5: Zero enemy pieces dominate**
    - **Validates: Requirements 7.4, 8.4, 10.5**

  - [ ]* 2.7 Write property test for best-score selection
    - **Property 6: Bob plays a highest-scoring candidate**
    - **Validates: Requirements 4.2, 4.3, 5.2, 5.3, 8.1, 8.2**

  - [ ]* 2.8 Write property test for engine acceptance
    - **Property 7: Bob returns an action the engine accepts**
    - **Validates: Requirements 8.5, 10.1**

  - [ ]* 2.9 Write property test for determinism
    - **Property 8: Bob is deterministic for a seed**
    - **Validates: Requirements 8.3, 10.4**

  - [ ]* 2.10 Write property test for state immutability
    - **Property 9: Evaluation does not modify the state**
    - **Validates: Requirements 5.5**

  - [ ]* 2.11 Write unit and benchmark tests for Bob
    - Empty board returns the center on 9, 13, 19
    - All candidates rejected (stubbed `apply`) returns pass
    - Last-enemy-capturing placement is preferred
    - Winning pass is chosen
    - Timed test: dense 19x19 mid-game state returns within 500 ms
    - _Requirements: 4.4, 4.5, 8.4, 9.2, 10.5_

- [x] 3. Dispatch AI requests by player
  - [x] 3.1 Update `packages/client/src/ai/search.ts`
    - Add optional `player?: PlayerId` to `AIRequest`
    - In `handleAIRequest`, call `bobBestAction` with `createRng(seed)` for `do-better-bob`, otherwise `searchBestAction`; keep the existing try/catch pass fallback
    - Leave UCT algorithm and parameters unchanged
    - _Requirements: 1.3, 9.1, 9.4, 9.5_

  - [ ]* 3.2 Write unit tests for dispatch
    - `do-better-bob` returns an engine-accepted action
    - Missing, `uct-mcts` and `bogus` players match `searchBestAction` for the same seed and injected clock
    - _Requirements: 1.3, 9.1, 9.4, 9.5_

- [x] 4. Single-player controller and persistence
  - [x] 4.1 Update `packages/client/src/controller/LocalStore.ts`
    - Add optional `opponent` to `SavedGame`; write it on save, read with `resolvePlayer` on load; keep `SAVE_VERSION` at 1
    - _Requirements: 2.3, 2.5_

  - [x] 4.2 Update `packages/client/src/controller/GameController.ts`
    - Add `opponent` to `StartOptions` (default `DEFAULT_PLAYER`), store it in `startNew` and `restore`, add `getOpponent()`
    - Send `player` in AI requests; name the player in the unusable-move notice; keep it across `undo`
    - _Requirements: 1.5, 2.3, 2.4, 2.5, 9.3_

  - [ ]* 4.3 Write unit tests for controller and store
    - Request carries the chosen player on every computer move and after `undo`
    - Fallback notice names the player; never-resolving client triggers the timeout fallback
    - LocalStore round trip of `opponent`; save without `opponent` loads as `uct-mcts`
    - _Requirements: 1.5, 2.3, 2.5, 9.3_

- [x] 5. Spectator controller
  - [x] 5.1 Update `packages/client/src/spectator/SpectatorController.ts`
    - Add `SpectatorPlayers`, accept `players` in `start`, reuse in `restart`, add `getPlayers()`
    - Send `player: this.players[snapshot.toMove]`; name the player in the fallback notice
    - _Requirements: 1.5, 3.4, 3.5_

  - [ ]* 5.2 Write unit tests for spectator routing
    - All four player pairings route requests per side
    - `restart()` keeps the players
    - _Requirements: 3.4, 3.5_

- [x] 6. UI and wiring
  - [x] 6.1 Update `packages/client/src/ui/GameUI.ts`
    - Add the opponent select (single mode) and Black/White selects (spectator mode), default UCT MCTS, toggled in `syncForm`
    - Extend `NewGameRequest` with `opponent` and `spectatorPlayers`; add `opponentName` and `players` to the UI contexts
    - Show `Opponent: <name>`, `<name> is thinking...`, `Black: <name>` / `White: <name>`; widen the spectator thinking regex; remove the visible "Computer" labels
    - _Requirements: 1.2, 1.4, 2.1, 2.2, 2.4, 3.1, 3.2, 3.3_

  - [x] 6.2 Update `packages/client/src/main.ts`
    - Pass `opponent` to `controller.startNew` and `spectatorPlayers` to `spectator.start`, and supply names to the UI contexts
    - _Requirements: 2.3, 3.4, 3.5_

  - [ ]* 6.3 Write jsdom tests for the setup form and labels
    - Opponent select only in single mode; per-side selects only in spectator mode; both default to UCT MCTS
    - Labels and thinking messages use player names; no "Computer" label remains
    - _Requirements: 1.2, 1.4, 2.1, 2.2, 2.4, 3.1, 3.2, 3.3_

- [x] 7. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Property tests use fast-check with at least 100 runs and a tag comment `Feature: do-better-bob-ai, Property N: <title>`
- Unit tests validate specific examples and edge cases

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1"] },
    { "id": 1, "tasks": ["2.1"] },
    { "id": 2, "tasks": ["2.2", "3.1", "4.1", "5.1"] },
    { "id": 3, "tasks": ["2.3", "3.2", "4.2", "5.2"] },
    { "id": 4, "tasks": ["2.4", "4.3", "6.1"] },
    { "id": 5, "tasks": ["2.5", "6.2"] },
    { "id": 6, "tasks": ["2.6", "6.3"] },
    { "id": 7, "tasks": ["2.7"] },
    { "id": 8, "tasks": ["2.8"] },
    { "id": 9, "tasks": ["2.9"] },
    { "id": 10, "tasks": ["2.10"] },
    { "id": 11, "tasks": ["2.11"] },
    { "id": 12, "tasks": ["7"] }
  ]
}
```
