# Implementation Plan: Proliferator AI

## Overview

The design uses TypeScript, so all tasks use TypeScript with vitest and fast-check. Proliferator reuses the player-identity dispatch from `do-better-bob-ai`, so the controllers, store and UI need no code changes. Work proceeds in order: player identity, Proliferator's pure algorithm, worker dispatch, then tests that confirm the existing wiring handles the third player.

## Tasks

- [x] 1. Extend player identity
  - Update `packages/client/src/ai/players.ts`: add `'proliferator'` to `PlayerId`, append it to `PLAYER_IDS` after `'do-better-bob'`, and add `proliferator: 'Proliferator'` to `PLAYER_NAMES`
  - Leave `isPlayerId`, `resolvePlayer` and `DEFAULT_PLAYER` unchanged
  - _Requirements: 1.1, 1.3, 1.4, 1.5_

- [x] 2. Implement Proliferator
  - [x] 2.1 Implement `packages/client/src/ai/proliferator.ts`
    - Add `ProliferatorOptions`, `proliferationScore` and `proliferatorBestAction` with the `apply` test seam
    - Import `bobCandidatePoints`, `WIN_SCORE`, `LOSS_SCORE`, `DRAW_SCORE` from `./bob` and only types from `./search`
    - Return `pass` when the game is not playing or every candidate is rejected; break ties with `options.rng`
    - Export it from `packages/client/src/ai/index.ts`
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 6.1, 6.2, 6.3, 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 8.1, 8.2, 8.3, 8.4, 8.5_

  - [ ]* 2.2 Write property test for candidate points
    - **Property 1: Proliferator's candidates equal Bob's candidates**
    - **Validates: Requirements 5.1**

  - [ ]* 2.3 Write property test for the score
    - **Property 2: Proliferation_Score equals the Own_Pieces count, independent of Enemy_Pieces, monotone in Own_Pieces**
    - **Validates: Requirements 7.1, 7.2, 7.3, 10.2, 10.3**

  - [ ]* 2.4 Write property test for terminal ranking
    - **Property 3: Terminal Next_States rank by Bob's win/draw/loss convention, above or below every non-terminal score**
    - **Validates: Requirements 7.4, 7.5, 7.6**

  - [ ]* 2.5 Write property test for best-score selection
    - **Property 4: Proliferator plays a highest-scoring accepted candidate**
    - **Validates: Requirements 5.2, 5.3, 6.1, 6.2, 8.1, 8.4, 10.1**

  - [ ]* 2.6 Write property test for determinism
    - **Property 5: Proliferator is deterministic for a seed**
    - **Validates: Requirements 8.3, 10.4**

  - [ ]* 2.7 Write property test for state immutability
    - **Property 6: Evaluation does not modify the state**
    - **Validates: Requirements 6.3**

  - [ ]* 2.8 Write unit and benchmark tests for Proliferator
    - Empty board returns the center on 9, 13, 19
    - All candidates rejected (stubbed `apply`) returns pass
    - Placement with the largest own-piece gain is chosen even if it leaves more enemy pieces than an alternative
    - Winning pass is chosen; a non-losing candidate is preferred over a losing one
    - Non-playing state returns pass
    - Timed test: dense 19x19 mid-game state returns within 500 ms
    - _Requirements: 5.4, 5.5, 7.2, 7.5, 7.6, 8.5, 9.2_

- [x] 3. Dispatch AI requests to Proliferator
  - [x] 3.1 Update `packages/client/src/ai/search.ts`
    - Add a `proliferator` branch in `handleAIRequest` that calls `proliferatorBestAction` with `createRng(seed)`
    - Keep the existing try/catch pass fallback and the `do-better-bob` and UCT branches unchanged
    - _Requirements: 9.1, 9.4, 9.5, 9.6_

  - [ ]* 3.2 Write property test for player resolution
    - **Property 7: Player identifier resolution**
    - **Validates: Requirements 1.4, 1.5, 9.5, 10.5**

  - [ ]* 3.3 Write unit tests for dispatch and registry
    - `proliferator` returns an engine-accepted action
    - Missing, `uct-mcts`, `do-better-bob` and `bogus` players behave as before for the same seed and injected clock
    - `PLAYER_IDS` lists `proliferator` last; `PLAYER_NAMES.proliferator === 'Proliferator'`; `isPlayerId('proliferator')` is true
    - _Requirements: 1.1, 1.3, 1.4, 9.4, 9.5, 9.6, 10.6_

- [x] 4. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 5. Verify existing wiring with the third player
  - [ ]* 5.1 Write unit tests for controller and store
    - `GameController` with a fake client: `opponent: 'proliferator'` is sent on every computer move and after `undo`; the fallback notice names "Proliferator"
    - `LocalStore` round trip of `opponent: 'proliferator'`; a save without `opponent` or with an unknown one loads as `uct-mcts`
    - _Requirements: 2.3, 2.4, 2.5, 4.1, 4.2, 4.3, 4.4, 10.6_

  - [ ]* 5.2 Write unit tests for spectator routing
    - Pairings including `proliferator` on one or both sides route requests per side
    - `restart()` keeps the players
    - _Requirements: 3.4, 3.5_

  - [ ]* 5.3 Write jsdom tests for the setup form and labels
    - Opponent select and both spectator selects list "Proliferator" third, after "UCT MCTS" and "Do Better Bob", and default to UCT MCTS
    - Opponent, thinking and Black/White labels show "Proliferator" when selected
    - _Requirements: 1.2, 1.3, 2.1, 2.2, 2.4, 3.1, 3.2, 3.3, 10.6_

- [x] 6. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Property tests use fast-check with at least 100 runs and a tag comment `Feature: proliferator-ai, Property N: <title>`
- Unit tests validate specific examples and edge cases
- Controllers, `LocalStore` and `GameUI` already generalize over `PLAYER_IDS`, so task 5 only adds tests

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1"] },
    { "id": 1, "tasks": ["2.1"] },
    { "id": 2, "tasks": ["2.2", "3.1"] },
    { "id": 3, "tasks": ["2.3", "3.2"] },
    { "id": 4, "tasks": ["2.4", "3.3"] },
    { "id": 5, "tasks": ["2.5", "5.1"] },
    { "id": 6, "tasks": ["2.6", "5.2"] },
    { "id": 7, "tasks": ["2.7", "5.3"] },
    { "id": 8, "tasks": ["2.8"] },
    { "id": 9, "tasks": ["4"] },
    { "id": 10, "tasks": ["6"] }
  ]
}
```
