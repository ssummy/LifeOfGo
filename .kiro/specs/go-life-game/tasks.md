# Implementation Plan: Go-Life

## Overview

Implementation is in TypeScript as an npm workspace with three packages: `engine` (pure, no DOM or Node APIs), `server` (Node.js with `ws`), and `client` (Vite, Canvas). The engine is built first and tested bottom-up (board, Go, Life, config, repetition, scoring, turn resolution, serializer). The server, computer opponent, and client then build on it. Tests use Vitest and fast-check. Each property test runs at least 100 iterations and carries the tag `Feature: go-life-game, Property N: <text>`.

## Tasks

- [x] 1. Set up workspace and engine foundations
  - Create npm workspace with `packages/engine`, `packages/server`, `packages/client`
  - Configure TypeScript, Vitest, fast-check, and Vite (client only)
  - Define engine types in `types.ts`: `Team`, `Cell`, `Point`, `GameConfig`, `Action`, `RejectReason`, `Result`, `GameState`, `HistoryEntry`, `TurnTrace`, `GameResult`, `ScoreBreakdown`
  - Build the engine package without DOM and Node type libs, and add a lint rule that forbids `window`, `document`, `fs`, and `process` imports in it
  - _Requirements: 15.7, 16.1, 16.2, 16.4, 16.5, 16.6_

- [x] 2. Implement board primitives
  - [x] 2.1 Implement `board.ts`
    - Flat `Uint8Array` board, precomputed orthogonal and Moore neighbor tables per size (9, 13, 19) with no wrap-around
    - Group flood fill and liberty computation
    - _Requirements: 1.4, 3.1_

  - [ ]* 2.2 Write property test for neighbor tables
    - **Property 1: Neighbor tables are bounded, symmetric, and sized by position**
    - **Validates: Requirements 1.4**

  - [ ]* 2.3 Write property test for groups and liberties
    - **Property 2: Groups partition stones and liberties are empty orthogonal neighbors**
    - **Validates: Requirements 3.1**

- [x] 3. Implement Go captures and Life generation
  - [x] 3.1 Implement `go.ts`
    - `captureZeroLiberty(board, team)` removing zero-liberty groups of a team
    - Helper to capture enemy groups adjacent to a placed stone
    - _Requirements: 3.2, 3.3, 3.4_

  - [ ]* 3.2 Write property test for capture
    - **Property 3: Capture removes exactly the zero-liberty groups**
    - **Validates: Requirements 3.2, 3.4**

  - [x] 3.3 Implement `life.ts`
    - `lifeGeneration(board)` writing to a second array for simultaneous update
    - Team-specific birth (exactly 3 friendly, tie of 3 and 3 stays empty), survival with 2 or 3 friendly and at most 3 total
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9_

  - [ ]* 3.4 Write property test for Life per-cell rules
    - Include a generator biased toward exactly-3-neighbor patterns
    - **Property 4: Life generation matches the per-cell rules**
    - **Validates: Requirements 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8**

  - [ ]* 3.5 Write property test for team symmetry
    - **Property 5: Life generation is team-symmetric**
    - **Validates: Requirements 4.9, 15.5**

  - [ ]* 3.6 Write property test for mirror symmetry
    - **Property 6: Life generation is mirror-symmetric**
    - **Validates: Requirements 15.4**

  - [ ]* 3.7 Write property test for size and empty-board preservation
    - **Property 7: Life generation preserves size and the empty board**
    - **Validates: Requirements 15.2, 15.3**

- [x] 4. Implement config, repetition rule, and scoring
  - [x] 4.1 Implement `config.ts`
    - `validateConfig(partial)` with defaults (size 19, komi 6.5, activation turn 15, grace turns 20, superko) and range checks
    - _Requirements: 1.1, 1.2, 1.5, 13.1, 13.2, 13.3, 13.4_

  - [ ]* 4.2 Write property test for config validation
    - **Property 19: Config validation accepts exactly the allowed ranges**
    - **Validates: Requirements 13.3, 13.4**

  - [x] 4.3 Implement `repetition.ts`
    - `RepetitionRule` interface, `PositionalSuperko` using position keys (board string plus player to move), registry with an unimplemented `border` stub
    - _Requirements: 7.1, 7.2, 7.4, 7.5_

  - [x] 4.4 Implement `score.ts`
    - `scoreArea(state)`: flood fill empty regions, ownership by bordering teams, stones plus owned empty plus komi for white, winner or draw
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7_

  - [ ]* 4.5 Write property test for area scoring
    - **Property 14: Area scoring follows ownership and the score formula**
    - **Validates: Requirements 8.2, 8.3, 8.4, 8.5, 8.6**

- [x] 5. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 6. Implement turn resolution
  - [x] 6.1 Implement `turn.ts`
    - `newGame(config?)`, `applyAction` (place, pass, resign) following the step sequence and producing `TurnTrace`, `legalMoves`, `undo`
    - Rejections for game-over, out-of-bounds, occupied, suicide, repetition; no mutation of input state
    - Life runs only when `turnNumber >= lifeActivationTurn`; step 4 removes opponent groups first, then active
    - Two consecutive passes end the game with `scoreArea`; resign ends the game with the other team as winner
    - Export public API from the engine package index
    - _Requirements: 1.3, 2.1, 2.2, 2.3, 2.4, 2.5, 3.3, 5.1, 5.2, 5.3, 5.4, 5.5, 6.1, 6.2, 6.3, 6.4, 6.5, 7.2, 7.4, 9.6, 13.5_

  - [ ]* 6.2 Write property test for rejected actions
    - Use a reachable-state generator on 9x9 boards with low activation turns
    - **Property 8: Rejected actions leave the state unchanged**
    - **Validates: Requirements 2.2, 2.3, 2.5**

  - [ ]* 6.3 Write property test for turn resolution against a reference
    - Write an independent naive reference implementation in the test file
    - **Property 9: Turn resolution equals the specified step sequence**
    - **Validates: Requirements 2.1, 3.3, 5.1, 5.2, 5.3, 5.4, 6.1, 15.8**

  - [ ]* 6.4 Write property test for no zero-liberty groups
    - **Property 10: No zero-liberty group remains after resolution**
    - **Validates: Requirements 15.6**

  - [ ]* 6.5 Write property test for recorded positions
    - **Property 11: Resolved positions are recorded**
    - **Validates: Requirements 5.5**

  - [ ]* 6.6 Write property test for superko
    - **Property 12: Superko is enforced on the post-resolution position**
    - **Validates: Requirements 7.2, 7.4**

  - [ ]* 6.7 Write property test for game end
    - **Property 13: Two passes or a resignation end the game**
    - **Validates: Requirements 6.2, 6.3**

  - [ ]* 6.8 Write property test for determinism and fixed config
    - **Property 15: The engine is deterministic and config is fixed**
    - **Validates: Requirements 15.1, 13.5**

  - [ ]* 6.9 Write property test for undo
    - **Property 20: Undo restores the earlier state**
    - **Validates: Requirements 9.6**

  - [ ]* 6.10 Write engine unit tests
    - Defaults and setup, single-stone capture, capture filling own last liberty, snapback, suicide rejection
    - Life examples: blinker, block, 3 friendly plus 1 enemy removed, 3 and 3 stays empty, edge birth
    - Pass still runs Life after activation, two passes end the game, auto-pass with no legal move, injected stub `RepetitionRule`
    - Scoring: draw, komi decides, region bordering both teams unowned
    - _Requirements: 1.2, 1.3, 1.5, 3.3, 4.5, 4.8, 5.2, 6.2, 6.4, 7.5, 8.7, 13.2_

- [x] 7. Implement the serializer
  - [x] 7.1 Implement `serializer.ts`
    - `serialize(state)` writes `version`, config, move list, resigned flag
    - `parse(text)` validates the schema, replays moves from an empty board, and returns `{ ok: false, error }` instead of throwing
    - _Requirements: 14.1, 14.2, 14.3, 14.4, 14.5_

  - [ ]* 7.2 Write property test for round trip
    - **Property 16: Serialization round trip**
    - **Validates: Requirements 14.1, 14.2, 14.3, 10.5**

  - [ ]* 7.3 Write property test for replay determinism
    - **Property 17: Replay determinism**
    - **Validates: Requirements 14.5**

  - [ ]* 7.4 Write property test for invalid input
    - **Property 18: Invalid serialized text is rejected without throwing**
    - **Validates: Requirements 14.4**

- [x] 8. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 9. Implement the protocol and game server
  - [x] 9.1 Implement `protocol.ts` and share-link helpers
    - `zod` schemas for all client and server messages, 4 KB size cap, validator function
    - `buildShareLink(code)` and `parseShareLink(url)` that never include a token
    - _Requirements: 12.15, 12.16, 12.19, 12.22_

  - [ ]* 9.2 Write property test for message validation
    - **Property 24: Message validation accepts valid messages and discards others**
    - **Validates: Requirements 12.15**

  - [ ]* 9.3 Write property test for share link round trip
    - **Property 26: Share link round trip contains no token**
    - **Validates: Requirements 12.16, 12.22**

  - [x] 9.4 Implement the `Room` class in `packages/server`
    - Authoritative `GameState`, two seats with 128-bit tokens, creator config, turn check, `applyAction` validation, auto-pass when no legal move
    - _Requirements: 6.4, 12.5, 12.6, 12.7, 12.8, 12.9, 13.6_

  - [ ]* 9.5 Write property test for room action validation
    - **Property 23: The room rejects out-of-turn and illegal actions**
    - **Validates: Requirements 12.8**

  - [x] 9.6 Implement `RoomManager` and the WebSocket endpoint
    - Unique 6-character room codes, create and join flow with descriptive errors, presence messages
    - 120 s reconnection window with token, forfeit on expiry, room deletion after 1 hour, discard invalid messages
    - _Requirements: 12.1, 12.2, 12.3, 12.4, 12.5, 12.10, 12.11, 12.12, 12.14, 12.15_

  - [ ]* 9.7 Write property test for room code uniqueness
    - **Property 25: Room codes are unique**
    - **Validates: Requirements 12.1**

  - [ ]* 9.8 Write server integration tests
    - Real `ws` clients with fake timers: create and join, broadcast, disconnect notice, reconnect within 120 s, forfeit after window, room deletion, creator config applied to both
    - _Requirements: 12.1, 12.2, 12.3, 12.4, 12.6, 12.7, 12.10, 12.11, 12.12, 12.14, 13.6_

- [x] 10. Implement the computer opponent
  - [x] 10.1 Implement flat Monte Carlo search and Web Worker wrapper
    - Candidate restriction near stones plus pass, round-robin playouts of at most 40 plies, `scoreArea` evaluation, injected seeded PRNG, 3000 ms default budget
    - Worker entry that accepts `AIRequest` and returns `AIResponse`; fall back to pass if no legal action
    - _Requirements: 11.1, 11.3, 11.4, 11.6, 11.7_

  - [ ]* 10.2 Write property test for legal AI actions
    - Run the search in-process with a 20 ms budget
    - **Property 22: The computer chooses only legal actions**
    - **Validates: Requirements 11.1, 11.6**

- [x] 11. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 12. Implement the client
  - [x] 12.1 Implement the Renderer and Life preview helper
    - Canvas grid, hover highlight, stones with shape-based team marks, status bar, Pointer Events input
    - Preview function returning born and dying points from `lifeGeneration`
    - Erase_Animation scheduler (250 ms diagonal wipe, simultaneous per step, instant births, reduced-motion bypass) driven by `TurnTrace`
    - _Requirements: 5.6, 9.1, 9.2, 9.3, 9.4, 9.8, 9.9, 9.10, 9.11, 9.12, 9.13, 9.14_

  - [x] 12.2 Implement `NetClient` and share-link join flow
    - WebSocket client with reconnect backoff using the token from `sessionStorage`
    - Auto-join from `?room=CODE`, error display with manual code entry, clipboard copy with selectable-text fallback
    - _Requirements: 12.16, 12.17, 12.18, 12.19, 12.20, 12.21_

  - [ ]* 12.3 Write property test for Life preview
    - **Property 21: Life preview equals the next generation difference**
    - **Validates: Requirements 9.3**

  - [ ]* 12.4 Write renderer unit tests
    - Animation scheduler with fake timers (250 ms, simultaneous start, instant births, no animation under reduced motion)
    - Canvas snapshots of fixed boards, status bar content, shape-based team marks
    - _Requirements: 9.2, 9.4, 9.8, 9.10, 9.11, 9.12, 9.13, 9.14_

  - [x] 12.5 Implement `GameController` and `LocalStore`
    - Modes local, single, online; undo stack (single-player undo also removes the computer reply, disabled online)
    - Auto-pass when no legal move, save and restore through the serializer in `localStorage`, notice on restore failure
    - Post state to the AI worker, with timeout fallback to a random legal move or pass
    - Online mode sends actions and applies server broadcasts
    - _Requirements: 6.4, 9.6, 10.1, 10.2, 10.3, 10.4, 10.5, 11.2, 11.7, 12.13_

  - [x] 12.6 Implement the UI
    - Mode and team selection, game config form with validation, New Game, Pass, Resign, Undo controls, rejection messages, end-of-game score display, rules summary panel, preview and reduced-motion toggles, room code and Share_Link display
    - _Requirements: 2.4, 6.5, 7.3, 9.5, 9.7, 10.4, 11.2, 12.16, 13.1, 13.3, 13.4_

  - [ ]* 12.7 Write controller and UI unit tests
    - Mode selection, localStorage restore, Undo disabled online, single-player undo, share-link auto-join, error fallback to manual entry, clipboard success and fallback
    - _Requirements: 9.6, 10.1, 10.2, 10.3, 10.5, 12.13, 12.17, 12.18, 12.19, 12.20, 12.21_

  - [x] 12.8 Wire the application together
    - Client entry point connecting UI, controller, renderer, store, net client, and AI worker
    - Server entry point starting the WebSocket endpoint; client and server both import the shared engine package
    - _Requirements: 10.1, 10.2, 10.3, 12.9, 16.1, 16.3, 16.4, 16.5_

- [x] 13. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- Each property test lives in its own file and runs at least 100 iterations (more for Life and turn resolution)
- Properties 8 to 13, 15 to 17, and 20 use a reachable-state generator on 9x9 boards with activation turns 1 to 10
- The optional Border-based Repetition_Rule (Requirements 7.6 to 7.8) is not planned in this version; only the `RepetitionRule` interface and a stub are built
- Computer_Player strength improvements (Requirement 11.5) are out of scope

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1"] },
    { "id": 1, "tasks": ["2.1"] },
    { "id": 2, "tasks": ["2.2", "2.3", "3.1", "3.3", "4.1"] },
    { "id": 3, "tasks": ["3.2", "3.4", "3.5", "3.6", "3.7", "4.2", "4.3", "4.4"] },
    { "id": 4, "tasks": ["4.5"] },
    { "id": 5, "tasks": ["5"] },
    { "id": 6, "tasks": ["6.1"] },
    { "id": 7, "tasks": ["6.2", "6.3", "6.4", "6.5", "6.6", "6.7", "6.8", "6.9", "6.10"] },
    { "id": 8, "tasks": ["7.1"] },
    { "id": 9, "tasks": ["7.2", "7.3", "7.4"] },
    { "id": 10, "tasks": ["8"] },
    { "id": 11, "tasks": ["9.1"] },
    { "id": 12, "tasks": ["9.2", "9.3", "9.4", "10.1"] },
    { "id": 13, "tasks": ["9.5", "9.6", "10.2"] },
    { "id": 14, "tasks": ["9.7", "9.8"] },
    { "id": 15, "tasks": ["11"] },
    { "id": 16, "tasks": ["12.1", "12.2"] },
    { "id": 17, "tasks": ["12.3", "12.4", "12.5"] },
    { "id": 18, "tasks": ["12.6"] },
    { "id": 19, "tasks": ["12.7", "12.8"] },
    { "id": 20, "tasks": ["13"] }
  ]
}
```
