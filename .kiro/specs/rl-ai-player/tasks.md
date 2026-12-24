# Implementation Plan: RL AI Player

## Overview

The design uses TypeScript for the shared package, client, golden generator, Evo Bot trainer and Arena (vitest and fast-check), and Python for the RL trainer and the `pyengine` port (pytest and hypothesis). Work proceeds in this order: the shared `@go-life/learned` package, registry and dispatch in the client, inference code, golden vectors and `pyengine`, the trainers, then evaluation and finalization. Each step is wired in before the next begins.

Default game configuration: every task that needs a default configuration (golden vectors, tests, training configs, fixtures) reads the Engine `DEFAULT_CONFIG` (`packages/engine/src/config.ts`, currently `lifeActivationTurn` 15). No task hard-codes an activation turn as the default. Python code takes the default from the `defaultConfig` field of the golden `meta.json`.

Seeded openings (tasks 20 and 21, requirement 22) were added after tasks 1 to 19 were completed. They change only RL self-play data. The Opening_Library generator is Node and TypeScript, the loader and the self-play changes are Python, and the Node reference backend gets the same opening support. The completed tasks 1 to 19 are unchanged apart from the title of task 19, which is no longer the last checkpoint.

Tasks that train a model, run the Arena on the Reference_Machine, or commit trained artifacts are not part of this plan because they are runs, not code. The README (task 18.2) documents them.

## Tasks

- [x] 1. Create the shared package `@go-life/learned`
  - [x] 1.1 Scaffold the package and workspace wiring
    - Create `packages/learned` with `package.json` (name `@go-life/learned`, `main ./src/index.ts`, depends on `@go-life/engine`), `tsconfig.json`, `vitest.config.ts`, `build` and `typecheck` scripts like the engine package
    - Add `packages/learned` to the root workspaces, add `"@go-life/learned": "*"` to `packages/client/package.json`, and add the new ignore rules to `.gitignore` (`tools/training/checkpoints/`, `tools/training/runs/`, `tools/training/.venv/`, `__pycache__/`, `*.pyc`)
    - Create `src/constants.ts` (`LATENCY_BUDGET_MS`, `SIZE_CAP_BYTES` per player, `ARCH_LIMITS`, `WIN_SCORE`, `LOSS_SCORE`) and an initial `src/index.ts`
    - _Requirements: 9.6, 14.1, 14.2, 16.10_

  - [x] 1.2 Implement primitives
    - `src/rng.ts`: `Mulberry32` with `getState` and `setState`, and `deriveSeed(...ints)`
    - `src/sha256.ts`: `sha256Hex(bytes)` (FIPS 180-4)
    - Export both from `src/index.ts`
    - _Requirements: 9.7, 13.1, 13.3_

  - [ ]* 1.3 Write property test for SHA-256
    - **Property 5: SHA-256 matches the reference implementation**
    - Include explicit block-edge lengths 0, 55, 56, 63, 64 and 65 as examples
    - **Validates: Requirements 9.7**

  - [ ]* 1.4 Write unit tests for the generators
    - `Mulberry32` produces the same sequence as `createRng` in `ai/search.ts` for any seed
    - `deriveSeed` is pure, order sensitive and returns uint32 values
    - _Requirements: 13.1, 13.3_

- [x] 2. Implement the Model_Artifact format
  - [x] 2.1 Implement layers, manifest and weights modules
    - `artifact/layers.ts`: `LayerSpec`, `tensorSpecs`, `weightCount`, `validateArchitecture` (stem, 0 to 4 residual blocks, policy head, value head, channels at most 32, size within 1 MB)
    - `artifact/manifest.ts`: `ModelManifest` types for both kinds, `serializeManifest` (canonical text), strict `parseManifest`, `validateManifest`
    - `artifact/weights.ts`: `encodeWeights` and `decodeWeights` (Float32 little-endian)
    - _Requirements: 6.19, 8.4, 8.6, 9.2, 9.3, 9.13, 14.1, 14.2_

  - [ ]* 2.2 Write property test for the manifest
    - **Property 6: Manifest round trip**
    - **Validates: Requirements 8.4, 9.2, 9.13**

  - [x] 2.3 Implement sources, loader, exporter and fixtures
    - `artifact/source.ts`: `ArtifactSource`, `memorySource`, `fsSource`
    - `artifact/loader.ts`: `loadArtifact(source, expected)` with the checks in the design (size cap before the weight download, byte length, SHA-256, kind, owner, encoding version, feature set, weight length, architecture) returning `ok: false` with a `FallbackReason`
    - `artifact/exporter.ts`: `exportArtifact` writes both files, computes `weightBytes` and `sha256`, enforces the size cap and architecture limits, writes `experimental: true`
    - `fixtures.ts`: `makeFixtureNetwork` and `makeFixtureWeights` (seeded, bounded activations) for tests and tools
    - Export from `src/index.ts`
    - _Requirements: 8.5, 9.1, 9.3, 9.7, 9.8, 9.9, 9.10, 9.11, 9.12, 16.7_

  - [ ]* 2.4 Write property test for artifact defects
    - **Property 8: Any single artifact defect is rejected**
    - Use a table of defect functions with the expected reason, and assert that the unmodified artifact loads
    - **Validates: Requirements 8.5, 8.6, 9.3, 9.7, 9.8, 9.9, 9.10, 10.2, 10.3, 17.6**

- [x] 3. Implement position encoding and features
  - [x] 3.1 Implement `enc-v1`
    - `encoding/enc-v1.ts`: `PLANES`, `PACKED_LAYOUT`, `encodePacked`, `expandPacked` as in the plane table of the design (scalar planes use `lifeActivationTurn` from the state's config, never a literal)
    - _Requirements: 8.1, 8.3, 21.1_

  - [ ]* 3.2 Write property test for the encoding
    - **Property 12: Position encoding**
    - Compare against an independent plane-by-plane reference and check the color-swap symmetry
    - **Validates: Requirements 8.1, 8.3, 17.7**

  - [x] 3.3 Implement `feat-v1`
    - `features/feat-v1.ts`: `FEATURE_TABLE` (50 entries) and `extractFeatures(state, action, L)` for L from 20 to 50
    - _Requirements: 8.2, 8.3_

  - [ ]* 3.4 Write property test for features
    - **Property 13: Feature vector**
    - **Validates: Requirements 8.2, 17.11**

- [x] 4. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Implement player registry and dispatch in the client
  - [x] 5.1 Extend the player identity module
    - Edit `packages/client/src/ai/players.ts`: add `rl-bot` and `evo-bot` to `PlayerId`, `PLAYER_IDS` (order UCT MCTS, Do Better Bob, Proliferator, RL Bot, Evo Bot) and `PLAYER_NAMES`; add `LearnedPlayerId`, `LEARNED_PLAYER_IDS`, `isLearnedPlayer`
    - Export from `packages/client/src/ai/index.ts`
    - _Requirements: 1.1, 1.2, 1.4, 1.5, 1.6_

  - [ ]* 5.2 Write property test for player resolution
    - **Property 1: Player identifier resolution**
    - Add `players.test.ts` examples for names, ids, order and `isLearnedPlayer`
    - **Validates: Requirements 1.5, 1.6, 5.3, 17.3**

  - [x] 5.3 Implement `ai/playerLabels.ts`
    - `setPlayerModelInfo`, `getPlayerModelInfo`, `playerLabel`, `onPlayerLabelsChange`, `supportedSizesOf`, `setupNote`, `fallbackNotice`
    - Export from `packages/client/src/ai/index.ts`
    - _Requirements: 1.3, 10.4, 11.4, 11.5, 16.5_

  - [ ]* 5.4 Write property tests for labels and notices
    - **Property 3: Computer labels**
    - **Property 4: Notice and setup note content**
    - **Validates: Requirements 1.3, 10.4, 11.4, 11.5, 16.5, 17.12**

  - [x] 5.5 Implement `ai/learned/modelRegistry.ts`
    - `ModelRegistry` with `peek` and `ensure` (one shared in-flight load per player, at most 2 fetch attempts, integrity failures cached at once, independent state per player) and `defaultRegistry()` fetching `models/<id>/<file>` under `BASE_URL`
    - _Requirements: 9.5, 10.5, 10.7, 14.4_

  - [ ]* 5.6 Write property test for registry attempts
    - **Property 9: Registry attempts are bounded and failures are cached**
    - Add the example test that many concurrent `ensure` calls cause one fetch
    - **Validates: Requirements 10.5**

  - [ ]* 5.7 Write property test for registry independence
    - **Property 10: Registry players are independent**
    - **Validates: Requirements 10.7**

  - [x] 5.8 Implement `learnedAction` and the dispatch changes
    - New `ai/learned/learnedAction.ts` with an injectable chooser: not-loaded, failed and unsupported-size states return Bob's move (`bobBestAction` with `createRng(seed)`) and a fallback report; a non-playing game returns `pass`; a final `applyAction` guard
    - Edit `ai/search.ts`: add `FallbackReason`, `FallbackReport`, optional `AIResponse.fallback`, the learned branch in `handleAIRequest`, and `handleAIRequestAsync` that awaits `registry.ensure`; the existing `try/catch` returning `pass` is unchanged
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 10.1, 10.2, 10.3, 10.6, 11.2, 11.3, 12.5, 13.4_

  - [ ]* 5.9 Write property test for fallback and dispatch tests
    - **Property 11: Fallback plays Bob's move**
    - Extend `search.test.ts`: results for UCT MCTS, Bob, Proliferator and unknown ids equal the pre-change results for fixed states and seeds; learned dispatch with an injected registry; a throwing chooser gives a legal action; request without a seed
    - **Validates: Requirements 10.1, 10.2, 10.3, 10.6, 11.3, 16.6, 17.4**

  - [x] 5.10 Implement the serial worker runner
    - Export `createSerialRunner` and change `ai/ai.worker.ts` to post exactly one reply per request in request order, with `pass` for a throwing handler
    - _Requirements: 5.1, 5.4_

  - [ ]* 5.11 Write property test for the serial runner
    - **Property 26: Worker replies are ordered and complete**
    - **Validates: Requirements 5.4**

  - [x] 5.12 Update the controllers
    - `GameController` and `SpectatorController`: pass `res.fallback` to the notice logic, emit one notice per player, reason and size per game (a `Set` cleared in `startNew`, `restore` and `begin`), and use `playerLabel` instead of `PLAYER_NAMES` in labels and notices
    - _Requirements: 2.3, 2.4, 2.5, 3.3, 3.4, 5.5, 10.4_

  - [ ]* 5.13 Write controller and persistence tests
    - **Property 2: Saved game opponent round trip** (through `LocalStore`)
    - Fake `AIClient` tests: player id sent on every request, undo and restart keep the player, one fallback notice per key, unusable-move notice uses the label
    - **Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5, 3.2, 3.3, 3.4, 4.1, 4.2, 4.3, 4.4**

  - [x] 5.14 Implement model info, UI and startup wiring
    - New `ai/learned/modelInfo.ts` (`loadModelInfo` fetches only the manifest and returns `{ experimental, supportedSizes }` or `null`)
    - `ui/GameUI.ts`: option text, spectator labels and thinking text use `playerLabel`; subscribe with `onPlayerLabelsChange`; add `refreshPlayerNotes` (`gl-player-note`, `role="status"`) run from `syncForm`; the default board size stays unchanged
    - `main.ts`: call `loadModelInfo` for both learned players at startup and use `playerLabel` in `opponentName`
    - _Requirements: 1.3, 2.1, 2.2, 3.1, 3.2, 11.4, 11.5, 11.6, 14.4, 16.5_

  - [ ]* 5.15 Write UI and model info tests
    - `GameUI` in jsdom: option order and names, default selection `uct-mcts`, "experimental" text after `setPlayerModelInfo`, setup note for size 13 and none for 19, default size unchanged
    - `modelInfo.test.ts`: parsed info, `null` for missing or invalid manifests
    - _Requirements: 1.3, 1.4, 2.1, 3.1, 11.5, 11.6, 16.5, 17.12_

- [x] 6. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 7. Implement inference in `@go-life/learned`
  - [x] 7.1 Implement the policy/value network
    - `net/policyValueNet.ts`: `buildPolicyValueModel(manifest, weights)`, fully convolutional, Float64 activations with Float32 weights, outputs for every board size 9, 13 and 19 from the same weights
    - _Requirements: 14.1, 14.2, 14.3, 9.14_

  - [ ]* 7.2 Write property test for architecture and size independence
    - **Property 18: Architecture validation and size independence**
    - **Validates: Requirements 6.19, 14.1, 14.2**

  - [x] 7.3 Implement the evaluator and move selection
    - `heuristic/evaluator.ts`: `scoreFeatures` and `terminalScore` (terminal values from `WIN_SCORE` and `LOSS_SCORE`)
    - `players/select.ts`: `selectBest` (masked, lazy, non-finite aware)
    - _Requirements: 8.2, 12.1, 12.4, 13.3_

  - [ ]* 7.4 Write property test for masked selection
    - **Property 14: Masked best selection**
    - **Validates: Requirements 12.1, 12.4, 13.3**

  - [x] 7.5 Implement the RL and Evo move functions
    - `players/rlMove.ts`: `chooseRlMove` and `sampleRlMove` with the `passMinTurn` rule and lazy legality
    - `players/evoMove.ts`: `evoCandidates` (radius 2, cap `maxCandidates`, pass always evaluated) and `chooseEvoMove`
    - Export the net, evaluator, selection and both move modules from `src/index.ts`
    - _Requirements: 12.1, 12.2, 12.3, 12.5, 12.6, 13.1, 13.2, 14.3_

  - [ ]* 7.6 Write property test for RL Bot legality
    - **Property 15: RL Bot returns a legal action**
    - **Validates: Requirements 12.1, 12.2, 12.3, 12.5, 12.6, 17.1**

  - [ ]* 7.7 Write property test for Evo Bot move choice
    - **Property 16: Evo Bot plays the best one-ply move**
    - **Validates: Requirements 12.1, 12.2, 12.3, 12.5, 12.6, 17.11**

  - [ ]* 7.8 Write property test for determinism
    - **Property 17: Deterministic inference**
    - Spy on `Math.random` and the clock
    - **Validates: Requirements 13.1, 13.2, 17.2**

  - [ ]* 7.9 Write property test for export and load
    - **Property 7: Export then load round trip**
    - **Validates: Requirements 9.11, 9.14**

  - [x] 7.10 Wire the real choosers into `learnedAction`
    - Edit `ai/learned/learnedAction.ts` to call `chooseRlMove` and `chooseEvoMove` with `new Mulberry32(seed)`; a `fallback` result returns Bob's move with reason `non-finite`; a thrown error returns Bob's move with `internal-error`
    - _Requirements: 8.3, 10.6, 12.1, 12.4, 13.1_

  - [ ]* 7.11 Write dispatch integration tests with real fixture artifacts
    - `handleAIRequestAsync` for both players with in-memory artifacts: legal action on sizes 9, 13 and 19, Bob fallback on unsupported sizes, one load per player
    - _Requirements: 5.1, 9.5, 11.3, 12.2, 17.1_

- [x] 8. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 9. Implement the golden vector generator
  - [x] 9.1 Scaffold `tools/training`
    - `package.json` (`@go-life/training`, private, `tsx` pinned to the installed 4.23.16, `@types/node`), `tsconfig.json`, `vitest.config.ts`, scripts `golden`, `golden:check`, `typecheck`, `test`; add `tools/training` to the root workspaces
    - _Requirements: 7.22, 19.4_

  - [x] 9.2 Implement targeted case builders
    - `src/golden/cases.ts` covers every case family in design section 8.2 for sizes 9, 13 and 19; every case config starts from the Engine `DEFAULT_CONFIG` and overrides only the fields a case needs; the activation boundary cases use `lifeActivationTurn - 1`, `lifeActivationTurn` and `lifeActivationTurn + 1` computed from the case config
    - _Requirements: 19.5_

  - [x] 9.3 Implement complete games and the diff server
    - `src/golden/games.ts`: seeded games with policies `random-legal`, `random-with-passes` and `bob-mixed` (at least 60 per size, about 150 plies, plus 10 per size that stop at `maxTurns`), using `DEFAULT_CONFIG` for the base configuration
    - `src/golden/diff-server.ts`: reads action sequences from stdin and prints TypeScript Engine states
    - _Requirements: 19.6, 19.7_

  - [x] 9.4 Implement `generate.ts` and commit the fixtures
    - Write `meta.json` (with `engineVersion` hash, `encodingVersion`, `packedLayout`, `generatorVersion`, `seed`, `defaultConfig` copied from `DEFAULT_CONFIG`), `cases.json`, `games.json`, `encoder.json` (about 120 positions) and `artifact.json` into `tools/training/fixtures/golden/`, with canonical sorted-key JSON
    - Implement `golden:check` that regenerates into a temp directory and compares bytes
    - Generate and commit the files
    - _Requirements: 19.4, 19.5, 19.6, 21.2, 21.5_

  - [ ]* 9.5 Write vitest golden tests
    - Regeneration reproduces the committed files byte for byte; the TypeScript Engine passes its own recorded cases; `encodePacked` and `extractFeatures` equal the stored values; `buildPolicyValueModel` reproduces the stored outputs within 1e-5; the committed `meta.json` `defaultConfig` equals `DEFAULT_CONFIG`
    - _Requirements: 8.3, 9.14, 17.7, 19.4_

- [x] 10. Implement `pyengine` and the conformance gate
  - [x] 10.1 Scaffold the Python tooling
    - `tools/training/rl/requirements.txt` with `==` pins (torch for CUDA 12.1, numpy, pytest, hypothesis), pytest configuration, `tests/conftest.py` with a golden loader and a CPU and CUDA device fixture
    - _Requirements: 6.9, 17.18_

  - [x] 10.2 Implement `reference.py`
    - Line-by-line single-game port of `turn.ts`, `go.ts`, `life.ts` and `score.ts` in plain Python
    - _Requirements: 18.1, 18.2, 19.1_

  - [ ]* 10.3 Write the reference golden test
    - `tests/test_reference.py`: `reference.py` passes every case and game in the golden files
    - _Requirements: 19.1, 19.2_

  - [x] 10.4 Implement board, group and Life tensors
    - `pyengine/board.py` (neighbor tables, fixed-seed Zobrist keys, `GameBatch` state), `groups.py` (label propagation with the iteration cap `N + 1`), `life.py` (batched Moore-neighbor generation)
    - _Requirements: 18.1, 18.3, 18.6_

  - [x] 10.5 Implement `rules.py`
    - Gate, place, capture, suicide, `lifeAndCapture` order, 128-bit superko table, commit, pass, resign and game end
    - _Requirements: 18.1, 18.2, 18.4, 18.5_

  - [x] 10.6 Implement scoring and legal masks
    - `pyengine/score.py` (area score, komi, neutral regions) and `legal.py` (`legal_mask_full`, `is_legal_lazy`)
    - _Requirements: 18.2, 18.4, 19.3, 19.12_

  - [x] 10.7 Implement the Python encoder
    - `pyengine/encode.py` builds the `enc-v1` packed planes, scalar planes and expanded tensor from batch tensors, including the one-generation Life planes
    - _Requirements: 21.1, 21.3, 21.4_

  - [ ]* 10.8 Write the engine conformance property test
    - **Property 27: Python engine equals TypeScript Engine**
    - `tests/test_conformance.py`: golden cases and games, differential test against `diff-server.ts` (`GL_DIFF_GAMES`, printing the seed and first diverging step), legal mask equivalence, reference cross-check, CUDA parity test skipped without CUDA
    - **Validates: Requirements 18.1, 18.2, 18.4, 18.5, 19.1, 19.2, 19.3, 19.7, 19.11, 19.12**

  - [ ]* 10.9 Write the encoder conformance property test
    - **Property 28: Python encoder equals the shared encoder**
    - `tests/test_encoder.py`: golden encoder vectors, version mismatch message naming both versions, states from differential games
    - **Validates: Requirements 8.3, 21.1, 21.2, 21.4, 21.7**

  - [ ]* 10.10 Write the mutation test
    - Break one rule at a time in a copy of `pyengine` (suicide check, capture order after Life, activation turn comparison) and assert the conformance suite fails
    - _Requirements: 19.8, 17.17_

  - [x] 10.11 Implement the startup conformance gate
    - `rl/conformance.py`: `run_golden_check()` verifies versions and layout, replays all targeted cases and 200 golden games, and exits non-zero naming the check and first diverging case
    - _Requirements: 6.30, 19.9, 19.10_

  - [ ]* 10.12 Write the gate test
    - A corrupted golden file and a stale engine version make `run_golden_check` exit non-zero naming the check
    - _Requirements: 6.30, 19.9_

- [x] 11. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 12. Implement Node reference self-play
  - [x] 12.1 Implement the sample record format
    - `packages/learned/src/samples.ts`: `writeSamples` and `readSamples` (magic `GLSAMP1\0`, JSON header with layout, fixed-size records); export from `src/index.ts`
    - _Requirements: 6.3, 20.1_

  - [x] 12.2 Implement `selfplay/game.ts`
    - `playGame(masterSeed, iteration, gameIndex, net, cfg)` with `sampleRlMove`, the temperature schedule, `applyAction` for rules and `scoreArea` at `maxTurns`
    - _Requirements: 6.3, 6.4, 6.11, 12.7_

  - [x] 12.3 Implement the worker pool and CLI
    - `selfplay/pool.ts` (`worker_threads`) and `selfplay/cli.ts` writing a sample file for a chunk of games
    - _Requirements: 6.6, 6.13, 20.9_

  - [ ]* 12.4 Write property test for Node self-play
    - **Property 19: Node reference self-play samples and rewards**
    - Add a test that 1 and 3 workers write byte-equal sample files
    - **Validates: Requirements 6.3, 6.4, 6.11, 7.12, 12.7, 15.11**

- [x] 13. Implement the RL trainer
  - [x] 13.1 Implement config validation
    - `rl/config.py` and `rl/config.default.json`: validate every field, exit non-zero naming the invalid field; the game configuration comes from the golden `defaultConfig`
    - _Requirements: 6.5, 6.9, 6.21_

  - [x] 13.2 Implement the model and exporter
    - `rl/model.py` (`PolicyValueNet` with BatchNorm) and `rl/export.py` (fold BatchNorm, write the shared artifact bytes and SHA-256, enforce the size cap and architecture limits)
    - _Requirements: 6.19, 9.11, 21.5, 21.6_

  - [ ]* 13.3 Write property test for language-independent artifacts
    - **Property 30: Artifact bytes are language independent**
    - Add the BatchNorm folding test (PyTorch eval output equals the folded float64 export within 1e-5)
    - **Validates: Requirements 9.11, 9.14, 21.5, 21.6**

  - [x] 13.4 Implement replay and checkpoints
    - `rl/data.py` (replay ring with the record dtype from the sample header) and `rl/checkpoint.py` (atomic write with `DONE` and `LATEST`, verification, resume, keep the last two)
    - _Requirements: 6.16, 6.17, 6.25, 6.26, 16.8, 16.9_

  - [x] 13.5 Implement batched self-play
    - `rl/phase_times.py` and `rl/batched_selfplay.py`: encode, forward, mask, per-game sampling streams from `deriveSeed`, resampling on rejection, refill and drain modes, rewards, `maxTurns` scoring, no `resign`
    - _Requirements: 6.3, 6.4, 6.13, 20.1, 20.2, 20.3, 20.4, 20.5, 20.6, 20.7_

  - [ ]* 13.6 Write property test for batched self-play
    - **Property 29: Batched self-play is valid, independent of batch composition, and reproducible**
    - **Validates: Requirements 6.3, 6.4, 6.13, 12.7, 20.2, 20.3, 20.5, 20.8, 20.10**

  - [x] 13.7 Implement the orchestrator
    - `rl/train.py` and `rl/selfplay_node.py`: conformance gate at start, timed sample and estimates, per-iteration JSON log with phase times, GPU memory estimate against `gpuMemoryLimitGB`, CUDA OOM handling (halve `gameBatchWidth` once, log it, exit non-zero on a second OOM), budget stop that finishes the current batch, training step with the on-policy loss, final export, resume
    - _Requirements: 6.10, 6.14, 6.20, 6.21, 6.22, 6.23, 6.24, 6.27, 6.28, 6.29, 6.30, 6.31, 20.7_

  - [ ]* 13.8 Write the RL trainer tests
    - CPU, 1 block, 8 channels: one iteration for each backend loads through the TypeScript loader; phase time sums; budget stop with checkpoint and exit 0; resume equals an uninterrupted run; determinism; loss masking and autocast; config and checkpoint corruption cases; pinned requirements; memory estimate; OOM halving with a mocked error; CUDA test skipped without a GPU
    - _Requirements: 6.8, 6.9, 6.16, 6.21, 6.22, 6.26, 6.31, 17.8, 17.9_

- [x] 14. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 15. Implement the Evolution_Trainer
  - [x] 15.1 Implement config and operators
    - `evo/config.ts` (validated fields, invalid field named in the error) and `evo/operators.ts` (`tournamentSelect`, `uniformCrossover`, `gaussianMutate`, `nextGeneration`, `initialPopulation` with the Bob-style prior)
    - _Requirements: 7.2, 7.3, 7.5, 7.6, 7.21_

  - [ ]* 15.2 Write property test for operators
    - **Property 20: Evolution operators**
    - **Validates: Requirements 7.5, 7.6, 17.14, 17.15**

  - [x] 15.3 Implement schedule, fitness and pool
    - `evo/schedule.ts` (pure `buildSchedule`), `evo/fitness.ts` (`playEvoGame` with `chooseEvoMove` and `bobBestAction`, `scoreArea` at `maxTurns`), `evo/pool.ts` (`worker_threads`)
    - _Requirements: 7.3, 7.4, 7.9, 7.12, 12.7_

  - [ ]* 15.4 Write property test for population and schedule
    - **Property 21: Population and fitness schedule**
    - **Validates: Requirements 7.3, 7.4, 7.9**

  - [x] 15.5 Implement checkpoints, the evolution loop and the CLI
    - `evo/checkpoint.ts` (JSON plus `DONE` SHA-256, atomic rename, `LATEST`), `evo/evolve.ts` (loop, budget stop, resume, export through `exportArtifact` with `search` and `progress`), `evo/cli.ts` (timed sample at startup, per-generation log)
    - _Requirements: 7.7, 7.8, 7.10, 7.11, 7.13, 7.14, 7.15, 7.16, 7.17, 7.19, 7.20, 16.8, 16.9_

  - [ ]* 15.6 Write property test for reproducibility and resume
    - **Property 22: Evolution is reproducible and resumable**
    - **Validates: Requirements 7.8, 7.10, 7.15, 16.9**

  - [ ]* 15.7 Write property test for checkpoint corruption
    - **Property 23: Evolution checkpoint round trip and corruption rejection**
    - **Validates: Requirements 7.14, 7.18**

  - [ ]* 15.8 Write the Evo trainer tests
    - Small configuration (population 6, `featureCount` 20, `maxTurns` 12): same seed gives the same checksum, fitness equal with 1 and 3 workers, resume equals an uninterrupted run, a 1-second budget stops with a checkpoint and a loadable artifact
    - _Requirements: 7.9, 7.10, 7.15, 7.20, 17.10_

- [x] 16. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 17. Implement evaluation (Arena), latency and finalization
  - [x] 17.1 Implement statistics and bars
    - `arena/stats.ts` (Wilson 95% interval, win rate, color alternation helper) and `bars.ts` (bars table, `meetsMin`, `meetsTarget`)
    - _Requirements: 15.3, 15.5, 15.8, 15.9_

  - [ ]* 17.2 Write property test for statistics
    - **Property 24: Arena statistics and color alternation**
    - **Validates: Requirements 15.3, 15.5, 17.16**

  - [x] 17.3 Implement agents, matches and the pool
    - `arena/agents.ts` (UCT MCTS at a configurable budget, Bob, Proliferator, `rl-bot` and `evo-bot` read through `fsSource` and the shared loader), `arena/match.ts`, `arena/pool.ts` (one retry of a failed game with the same seed), games scored with `scoreArea` at `maxTurns`; all games run on the TypeScript Engine
    - _Requirements: 6.32, 15.1, 15.2, 15.3, 15.4, 15.11_

  - [x] 17.4 Implement the latency benchmark
    - `arena/latency.ts` and the `fixtures/latency-positions.json` generator (30 positions: early, middle, late); median and p95 per player, `--latency-budget` capped at 300, over-budget flag, Reference_Machine record
    - _Requirements: 14.5, 14.6, 14.7, 14.8, 15.12_

  - [x] 17.5 Implement the report, finalize and the CLIs
    - `arena/report.ts` (JSON and Markdown reports with model checksum, matchups, intervals, bars, UCT budget, latency, wall-clock), `finalize.ts` (`experimentalFromReport`, rewrites only the manifest `experimental` field), `arena/cli.ts` (timed sample games and estimate before the first game), scripts `arena` and `finalize` in `tools/training/package.json`
    - _Requirements: 15.5, 15.6, 15.7, 15.10, 15.12, 16.1, 16.2, 16.3, 16.4, 16.7_

  - [ ]* 17.6 Write property test for bars and the experimental flag
    - **Property 25: Bars and experimental flag**
    - **Validates: Requirements 14.7, 14.8, 16.1, 16.2, 16.3, 16.7, 17.16**

  - [ ]* 17.7 Write Arena tests
    - Matchup list and default game counts, report round trip, `experimentalFromReport` cases, a tiny Bob-versus-Proliferator run twice with the same seed gives equal results, a tiny run with a 20 ms UCT budget records the budget in the report
    - _Requirements: 15.1, 15.2, 15.4, 15.5, 15.11, 16.7_

- [x] 18. Wire build output and documentation
  - [x] 18.1 Write build output and model allowlist tests
    - Client test that builds with Vite into a temp directory and asserts `models/<id>/manifest.json` and `weights.bin` exist for each shipped player and that nothing from `tools/training/checkpoints` appears; allowlist test over `packages/client/public/models`
    - _Requirements: 9.4, 9.15, 9.16, 17.13_

  - [x] 18.2 Add README and root scripts
    - `tools/training/README.md`: run instructions for both trainers, resume, the golden commands, the Arena, `finalize`, and the release run order
    - Root `package.json` scripts for `golden:check` and the training package `typecheck` and `test`
    - _Requirements: 6.1, 6.2, 7.1, 16.8, 19.4_

- [x] 19. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 20. Seeded openings for RL self-play
  - [x] 20.1 Implement the opening library format and the choice function
    - `tools/training/src/openings/format.ts`: `OpeningLibrary` types, `serializeLibrary` (canonical sorted-key JSON), strict `parseLibrary` (format, field types, `ply === moves.length`, counts, `bodySha256`), `validateLibrary`
    - `tools/training/src/openings/choose.ts`: `chooseOpening(seed, iteration, gameIndex, share, count)` with `Mulberry32(deriveSeed(seed, iteration, gameIndex, OPENING_TAG))`, draw 1 decides, draw 2 picks the index
    - Export `OPENING_TAG` (0x4f50454e) from `packages/learned/src/constants.ts`
    - _Requirements: 22.3, 22.9, 22.19, 22.20_

  - [x] 20.2 Implement the Opening_Generator and its CLI
    - `src/openings/generate.ts`: slots alternate Black and White to move, per-slot seeds `deriveSeed(librarySeed, slot, attempt)`, Proliferator-versus-Proliferator games (optional Bob mix share), ply drawn from the configured range with `postActivationShare` of draws above `DEFAULT_CONFIG.lifeActivationTurn` (read at run time, never a literal), discard games that end before the drawn ply, at most 50 attempts per slot
    - `worker_threads` pool over slot ranges, results written in slot order, atomic write (temporary file, rename), header with `engineVersion` (same hash as the golden `meta.json`), `agentVersion`, seeds, config, counts and `bodySha256`
    - `src/openings/cli.ts` and the script `openings` in `tools/training/package.json` (defaults: 2000 positions per side, ply range 20 to 120, output `runs/openings/library-19.json`)
    - _Requirements: 22.1, 22.2, 22.3, 22.4, 22.5, 22.6, 22.7, 22.8, 22.9_

  - [ ]* 20.3 Write property test for opening library defects
    - **Property 32: Opening library round trip and defect rejection**
    - Defect table: format, `bodySha256`, changed move, `ply`, counts, stale `engineVersion`, truncated file, invalid JSON
    - **Validates: Requirements 22.9, 22.10, 22.11**

  - [ ]* 20.4 Write property test for the generator
    - **Property 31: Opening libraries are deterministic and every stored opening is valid**
    - Tiny configurations (board 9 and 19, `perSide` 1 to 6), 1 and 3 workers give equal bytes, every move list replays on the TypeScript Engine, header activation turn equals `DEFAULT_CONFIG`
    - **Validates: Requirements 22.1, 22.2, 22.3, 22.4, 22.5, 22.6, 22.7, 22.8, 22.9**

  - [x] 20.5 Add opening golden vectors
    - `src/golden/generate.ts`: write `fixtures/golden/openings.json` from a small seeded library (sizes 9 and 19, positions before, at and after the activation turn, Black and White to move, positions after a pass), with the TypeScript states, superko board keys, legal move sets and a grid of `chooseOpening` results
    - `golden:check` covers the new file, then generate and commit it
    - _Requirements: 22.14, 22.15, 22.19_

  - [x] 20.6 Implement the Opening_Loader and extend the conformance gate
    - `rl/openings.py`: `load_library` (format, `bodySha256`, counts, `engineVersion` against the golden `meta.json`, each failure exits non-zero naming the file and the problem, stale versions name the regeneration command), plyRange filtering, batched replay through `pyengine` in chunks of 256, `OpeningStates` cache with the superko hash history, post-replay checks
    - `rl/conformance.py`: `run_golden_check()` also replays `openings.json` and compares every tensor, legal mask and hash history
    - _Requirements: 22.10, 22.11, 22.12, 22.13, 22.14_

  - [ ]* 20.7 Write property test for the Python opening replay
    - **Property 33: Python opening replay equals the TypeScript Engine**
    - Golden `openings.json`, libraries from the TypeScript generator through a subprocess, continuation with random actions, CPU and CUDA (skipped without CUDA)
    - Add a mutation test that zeroes the installed hash history and expects a failure
    - **Validates: Requirements 22.12, 22.13, 22.14, 22.15**

  - [x] 20.8 Add the `openings` config section and the share schedule
    - `rl/config.py` and `rl/config.default.json`: `openings` section (`enabled`, `libraryPath`, `openingShare`, `schedule`, `openingShareFloor`, `decayIterations`, `stepIteration`, `plyRange`, `shortGamePlies`), validation naming the invalid field, `open_share_at(cfg, iteration)` for the linear and step schedules
    - _Requirements: 22.16, 22.17, 22.18_

  - [ ]* 20.9 Write property test for the schedule and validation
    - **Property 34: Opening share schedule and configuration validation**
    - **Validates: Requirements 22.16, 22.17, 22.18**

  - [x] 20.10 Start batched self-play games from openings
    - `rl/batched_selfplay.py`: Python `choose_opening` equal to the TypeScript one, `start_game(slot, gameIndex)` for the initial fill and `refill` and `drain` modes (copy the cached state including the hash history, `net_plies` and `opening_ply` per slot), record samples only for network plies, temperature counted in network plies, pass rule and `maxTurns` on the Engine turn, no read of the library when the share is 0
    - _Requirements: 22.19, 22.20, 22.21, 22.22, 22.23, 22.24, 22.25, 22.27_

  - [x] 20.11 Support openings in the Node reference backend
    - `src/selfplay/game.ts`: optional openings provider, replay of the move list with `applyAction`, temperature in network plies; `src/selfplay/cli.ts`: `--openings`, `--opening-share`, `--iteration`; `rl/selfplay_node.py` passes them; unchanged path when the share is 0 or no library is given
    - _Requirements: 22.22, 22.23, 22.24, 22.25, 22.26_

  - [ ]* 20.12 Write property test for the opening choice
    - **Property 35: Opening choice is deterministic, batch independent and cross-language equal**
    - TypeScript and Python results equal on the golden grid and on generated inputs, `share` 0 and 1 edge cases, move sampling stream unchanged
    - **Validates: Requirements 22.19, 22.20, 22.25**

  - [ ]* 20.13 Write property test for self-play from openings
    - **Property 36: Self-play from openings records only network plies, is independent of batch composition, and equals baseline at share 0**
    - Fixture network, tiny library, mixed batches in `refill` and `drain` mode, byte equality with a run without the `openings` section, node-reference versus python-batched on the same opening and actions
    - **Validates: Requirements 22.21, 22.22, 22.23, 22.24, 22.25, 22.26, 22.27**

  - [x] 20.14 Wire openings into the orchestrator, logging and checkpoints
    - `rl/train.py`: load the library only when some iteration has a positive share, compute the share from the absolute iteration, log `openingShare`, `openingGames`, `meanGameLength`, `meanNetworkPlies`, `shortGamePlies` and `shortGameFraction` (also with openings disabled), a pure statistics helper, warning line at a fraction of 0.5 or more
    - `rl/checkpoint.py`: record `openings` (`enabled`, `librarySha256`, config) in `meta.json`, refuse a resume with a different library hash, treat a checkpoint without the record as `enabled: false`
    - _Requirements: 22.25, 22.28, 22.29, 22.30, 22.31, 22.32_

  - [ ]* 20.15 Write property test for short-game statistics
    - **Property 37: Short-game statistics**
    - **Validates: Requirements 22.31, 22.32**

  - [ ]* 20.16 Write the seeded openings trainer tests
    - Missing, corrupt and stale library each exit non-zero naming the file; illegal move list names the position index; invalid `openings` field names the field; resume with the same library equals an uninterrupted two-iteration run (CPU); resume with a changed library and an old checkpoint with a positive share exit non-zero; log fields and warning present
    - _Requirements: 22.10, 22.11, 22.13, 22.17, 22.28, 22.29, 22.30, 22.31, 22.32_

  - [x] 20.17 Update the README and scripts
    - `tools/training/README.md`: "Seeded openings" section with the generate command, defaults, how to disable, the rationale and the measured numbers (about 17 plies untrained from the empty board, about 241 plies and about 40 stones for Proliferator versus Proliferator), and the release run order step
    - Root `package.json` script for the training package `openings` command if the other training scripts are exposed there
    - _Requirements: 22.33, 22.34_

- [x] 21. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 22. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 23. Bounded policy loss (Requirement 23)
  - [x] 23.1 Add the new training fields, defaults and validation
    - `tools/training/rl/config.py`: add `training.normalizeAdvantages` (boolean, default true), `training.logpFloor` (number at most 0, `-Infinity` allowed for this field only, default `log(0.001)`) and `training.entropyWarn` (number at least 0, default 0.5), each error naming the dotted field; keep the existing `ConfigError` style
    - `tools/training/rl/config.default.json`: add the three fields and set `iterations` 1000, `training.replayRatio` 1, `training.learningRate` 0.0003, `training.replayWindow` 20000, `openings.openingShare` 0.9, `openings.openingShareFloor` 0.5, `openings.decayIterations` 200
    - Update existing tests that assert the old default values or the old config shape, so the existing suite still passes
    - _Requirements: 23.1, 23.4, 23.9, 23.10_

  - [x] 23.2 Implement the bounded policy term in `policy_value_loss`
    - `tools/training/rl/train.py`: compute the advantage `z - v.detach()`, its mean and population standard deviation over the valid records, the normalization with `+ 1e-8` behind `normalizeAdvantages`, the floor with `torch.clamp(logp, min=logpFloor)` for negative advantages, and return `advMean`, `advStd`, `policyCutFraction` and `policyBound` (max absolute used advantage times the absolute floor, 0 when the floor is `-inf`) in `terms`
    - Keep the value term, the entropy term, the masking and the temperature handling unchanged; fewer than 2 valid records gives a zero policy term and no error
    - _Requirements: 23.2, 23.3, 23.4, 23.5, 23.6, 23.7, 23.8_

  - [x] 23.3 Add the logging, the entropy warning and the resume comparison
    - `tools/training/rl/train.py`: aggregate `advMean`, `advStd`, `policyCutFraction` (mean over the steps), `policyLossMin` and `policyBound` (largest over the steps) into the per-iteration JSON line next to `entropy` and `policyLoss`; add the pure helper `entropy_warning(entropy, threshold, iteration)` and write its line when it is not `None`
    - Add `training.entropyWarn` to `RESUME_MAY_DIFFER`; confirm that `check_resume_config` compares `training.normalizeAdvantages` and `training.logpFloor` and that a checkpoint without them exits non-zero with a message that names the field and both values (no code change if the existing comparison already covers it)
    - _Requirements: 23.11, 23.12, 23.13, 23.14, 23.15_

  - [ ]* 23.4 Write property test for advantage normalization
    - `tools/training/rl/tests/test_bounded_loss.py` (pytest + hypothesis, at least 100 examples), reference implementation of the old loss kept in the test file
    - **Property 38: Advantage normalization has zero mean and unit spread**
    - **Validates: Requirements 23.2, 23.3**

  - [ ]* 23.5 Write property test for the lower bound
    - Same file, logits up to magnitude 50, finite `logpFloor`, `normalizeAdvantages` true and false
    - **Property 39: The policy loss is bounded below**
    - **Validates: Requirements 23.4, 23.6**

  - [ ]* 23.6 Write property test for zero gradient of cut records
    - Same file, gradient of the policy loss with respect to the logits, and the `policyCutFraction` count
    - **Property 40: Floor-cut records contribute zero gradient**
    - **Validates: Requirements 23.5, 23.11**

  - [ ]* 23.7 Write property test for the regression to the old formula
    - Same file, `normalizeAdvantages` false and `logpFloor` `-inf`, bit equality of policy, value, entropy and total loss on the CPU
    - **Property 41: The loss equals the old formula when both options are off**
    - **Validates: Requirements 23.7, 23.8**

  - [ ]* 23.8 Write unit tests for configuration, logging and resume
    - `tools/training/rl/tests/test_bounded_config.py`: each new field named in its validation error, defaults equal Requirement 23.9, the log line of one CPU iteration contains the new fields, `entropy_warning` threshold behavior, resume refused for a changed `training.logpFloor`, a changed `training.normalizeAdvantages` and a checkpoint without the fields (files unchanged), resume allowed for a changed `training.entropyWarn`
    - _Requirements: 23.1, 23.9, 23.10, 23.11, 23.12, 23.13, 23.14_

  - [ ]* 23.9 Write the synthetic entropy test
    - `tools/training/rl/tests/test_bounded_training.py`: fixture network, 64 all-losing records, 200 Adam steps with the real `policy_value_loss`, mean entropy stays above 1.0 (calibrate the threshold on the CPU, record the old-loss contrast in a comment)
    - _Requirements: 23.16_

  - [x] 23.10 Add the diagnostic checker and run the 10-minute CUDA acceptance check
    - `tools/training/rl/diagnostic_check.py`: read the per-iteration log of a run, print the entropy after iteration 5, the range of `policyLoss`, the largest `policyCutFraction` and `policyLossMin >= -policyBound` per iteration, and exit non-zero when the entropy is below the threshold (default 1.0) or the bound is violated
    - Run the diagnostic with the new defaults, `trainingBudgetSeconds` 600 and a new checkpoint directory, run the checker, and write the reported numbers into the README. The check reports numbers; reaching the strength bars is still a goal and not guaranteed
    - _Requirements: 23.17_

  - [x] 23.11 Update the README
    - `tools/training/README.md`: "Bounded policy loss" section under "Train RL Bot" with the change, the measured numbers (policyLoss -0.4 to -100..-435, entropy about 0.1, Arena 0/50 UCT, 35% Bob, 30% Proliferator, 0/100 Evo Bot; diagnostic entropy 2.3 to 0.5 in 4 iterations, policyLoss -24; White wins 86% to 100%), how to read `advMean`, `advStd`, `policyCutFraction`, `policyLossMin`, `policyBound`, `entropy` and the entropy warning, the new defaults, the acceptance numbers from task 23.10, and that the previous `rl-bot` checkpoint cannot be resumed (start a fresh run with a new `--checkpoint-dir`)
    - Update the defaults stated in the existing "Train RL Bot" and "Seeded openings" sections
    - _Requirements: 23.9, 23.18_

- [x] 24. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 25. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 26. Lookahead RL Bot (afterstate value player, Requirements 24 to 29)
  - [x] 26.1 Export the Evo Bot candidate generator and add afterstate golden cases
    - `packages/learned/src/players/evoMove.ts`: export `evoCandidates` (no behavior change) and re-export it from the package index
    - Golden generator script: add an afterstate file with, per case, the Candidate_Set (radius, cap), the packed and expanded `enc-v1` encoding of the afterstate of every candidate, the terminal flag and result, for sizes 9 and 19, states before, at and after the life activation turn, and both colors to move; `golden:check` covers the new file
    - _Requirements: 24.1, 29.1_

  - [x] 26.2 Implement the Python afterstate generation and the value network module
    - `tools/training/rl/afterstate.py`: `AfterstateValueNet` (stem, residual blocks, value head, tanh, no policy head, default 2 blocks x 16 channels, hidden 32, limits of 4 blocks and 32 channels), `candidate_sets(batch, radius, K)` as a tensor port of `evoCandidates` with identical order, `afterstates(batch, cands)` that applies up to B x K candidates with the Python_Engine and returns the states, a legality mask, terminal flags and results, and `encode_afterstates` using the existing Python encoder
    - Check the candidate sets and afterstate encodings against the golden file of task 26.1
    - _Requirements: 24.11, 24.12, 26.3, 26.4, 29.2, 29.3_

  - [x] 26.3 Implement and run the throughput benchmark
    - `tools/training/rl/bench_lookahead.py`: for B in {32, 64, 128} and K in {16, 32, 48} on the selected device, advance games from Opening_Library positions by self-play with the default network, and report plies per second, Afterstates per second, the seconds in Python_Engine work and in inference per ply, peak VRAM, and estimated games per 4 hours for 150 plies (and for 241 plies); write the table to `tools/training/reports`
    - Evaluate the Throughput_Gate (at least 2000 games per 4 hours at the default `gameBatchWidth` and training K), name the largest passing cell of the grid or state that none passes, and exit with status 3 when the gate fails
    - Run it on the GTX 1660 and keep the report file
    - _Requirements: 27.1, 27.2, 27.3, 27.4, 27.5, 27.6, 27.7_

  - [x] 26.4 Throughput decision gate: report to the user
    - Write the measured table and the gate result in the final message of the task. If the gate failed, propose the reduced training K or `gameBatchWidth` (the largest passing cell), update the defaults of tasks 26.10 and 26.11 accordingly, and stop for the user's decision before task 26.11 starts
    - _Requirements: 27.4, 27.5_

  - [x] 26.5 Add the afterstate-value model kind to the shared package
    - `packages/learned/src/artifact/manifest.ts`: `ModelKind` value `"afterstate-value"`, `AfterstateValueManifest` (encoding version, layers, `search`, `policy.passMinTurn`, `valuePerspective` "to-move-negated"), parse, validate and serialize with the checks of Requirement 25 criterion 3
    - `artifact/loader.ts`: accepted kinds per owner (`rl-bot`: both kinds, `evo-bot`: heuristic only), a `LoadedModel` variant for the new kind, the existing size cap
    - `artifact/exporter.ts` and `net/afterstateNet.ts`: export, and a forward pass (stem, residual blocks, value head, tanh) with `forward` and `forwardBatch`, in the same arithmetic as the policy net
    - Keep the policy-value path and its tests unchanged
    - _Requirements: 24.11, 24.12, 24.14, 25.1, 25.2, 25.3, 25.4, 25.5, 25.6, 25.8, 25.9_

  - [x] 26.6 Implement the Lookahead_Chooser
    - `packages/learned/src/players/lookaheadMove.ts`: candidates from `evoCandidates`, the pass rule with `passMinTurn`, `applyAction` per candidate, terminal scores, batched value evaluation, negated value scores, non-finite exclusion, `selectBest` with the seeded rng, fallback result `non-finite` when nothing is finite, a pass when no candidate is legal; defaults `maxCandidates` 32 and radius 2 for the exporter and the fixtures
    - _Requirements: 24.1, 24.2, 24.3, 24.4, 24.5, 24.6, 24.7, 24.8, 24.9, 24.10, 24.13_

  - [x] 26.7 Wire the new kind into the client
    - `packages/client/src/ai/learned/modelRegistry.ts`, `learnedAction.ts` and `modelInfo.ts`: keep the kind with the loaded model, choose `lookaheadMove` for `afterstate-value` and the existing `rlMove` for `policy-value`, read the experimental flag and supported sizes from either kind, fallback reasons as for the other kinds
    - _Requirements: 24.16, 25.5, 25.6, 25.7_

  - [x] 26.8 Support the new kind in the Arena, the latency benchmark and finalize
    - `tools/training/src`: the agent factory builds the lookahead agent from the manifest kind, the latency benchmark measures it (median and 95th percentile against the Latency_Budget, over-budget handling of Requirement 14.8), `finalize` accepts the kind and keeps rewriting `experimental` from the report
    - _Requirements: 24.15, 25.7_

  - [x] 26.9 Export the afterstate-value artifact from Python and check cross-language parity
    - `tools/training/rl/export.py`: write the `afterstate-value` artifact (BatchNorm folded, Float32 weights, manifest of Requirement 25, bytes equal to the TypeScript exporter for the same network and metadata); golden generator: add a fixture network and its values on the afterstate cases; Python and TypeScript outputs agree within 1e-5
    - _Requirements: 25.9, 25.10, 29.2_

  - [x] 26.10 Add the `trainer` and `lookahead` configuration
    - `tools/training/rl/config.py` and `config.default.json`: `trainer` ("lookahead" default, "policy"), the `lookahead` section with the defaults of the design (including `warmStart`), validation with dotted field names in the existing `ConfigError` style, `check_resume_config` comparison of `trainer` and the data-changing `lookahead` fields, a checkpoint without `trainer` counts as "policy"; update existing tests that assert the default config shape
    - _Requirements: 26.1, 26.2, 26.13, 26.14_

  - [x] 26.11 Implement lookahead self-play and TD(lambda) targets
    - `tools/training/rl/lookahead.py`: per ply candidate sets, one Afterstate_Batch, one forward pass over the legal non-terminal afterstates, scoring, terminal rules, softmax selection with the temperature schedule, per-game RNG streams from the Seed, iteration and game index, seeded openings, recording of the chosen afterstate encoding, mover and played value, the TD(lambda) targets at game end (`lambda` 0.8, clipped to [-1, 1], `scoreArea` at `maxTurns`), and the Phase_Times split into engine and inference
    - _Requirements: 26.3, 26.4, 26.5, 26.6, 26.7, 26.8, 26.9, 26.11, 26.18_

  - [x] 26.12 Implement the Lookahead_Trainer loop
    - `tools/training/rl/train.py` (dispatch on `trainer`) and the lookahead iteration code: replay window of afterstate records, MSE steps, Adam, the per-iteration log line with `valueLoss`, `meanChosenValue`, `candidateCount`, game length, short-game fraction and warning, `whiteWinShare`, `positionsPerSecond`, engine and inference seconds; checkpoint and resume, Training_Budget, conformance gate, OOM handling by halving `gameBatchWidth`, exit codes, export of the artifact with `experimental` true; the policy mode stays unchanged
    - _Requirements: 26.2, 26.10, 26.11, 26.12, 26.15, 26.16, 26.17, 26.19_

  - [x] 26.13 Implement the optional warm start
    - `tools/training/rl/warmstart.py` and a Node game generator in `tools/training/src` for Evo-versus-Evo games with the shipped Evo artifact; methods "off" (default), "evo-outcomes" and "evo-eval"; seeds from `deriveSeed`; completion recorded in the checkpoint and skipped on resume; missing Evo artifact exits non-zero naming the file; logs the loss at the start and the end
    - _Requirements: 28.1, 28.2, 28.3, 28.4, 28.5, 28.6, 28.7_

  - [ ]* 26.14 Write property test for candidate equivalence
    - TypeScript half in `packages/learned/src/players/candidates.test.ts`, Python half in `tools/training/rl/tests/test_afterstate_candidates.py` (golden file and differential states)
    - **Property 42: Candidate sets are equal across languages and bounded**
    - **Validates: Requirements 24.1, 26.4, 29.3**

  - [ ]* 26.15 Write property test for legality and determinism of the lookahead choice
    - `packages/learned/src/players/lookaheadMove.legal.test.ts`, fast-check, at least 100 runs
    - **Property 43: The lookahead choice is legal and deterministic**
    - **Validates: Requirements 24.3, 24.6, 24.10, 29.4**

  - [ ]* 26.16 Write property test for terminal ranking
    - `packages/learned/src/players/lookaheadMove.terminal.test.ts`
    - **Property 44: Terminal candidates are ranked like Evo Bot**
    - **Validates: Requirements 24.4, 24.6, 29.5**

  - [ ]* 26.17 Write property test for the constant value network
    - `packages/learned/src/players/lookaheadMove.constant.test.ts`
    - **Property 45: A constant value network reduces the choice to the tie-break**
    - **Validates: Requirements 24.5, 24.6, 29.6**

  - [ ]* 26.18 Write property test for afterstate encoding and value equivalence
    - `tools/training/rl/tests/test_afterstate_encoding.py` (pytest + hypothesis, golden vectors and differential states) and the TypeScript golden check
    - **Property 46: Afterstate encoding and value are equal across languages**
    - **Validates: Requirements 24.5, 24.12, 29.1, 29.2**

  - [ ]* 26.19 Write property test for the TD(lambda) targets
    - `tools/training/rl/tests/test_td_targets.py`, at least 100 examples
    - **Property 47: TD(lambda) targets are bounded and interpolate between one-step and Monte Carlo**
    - **Validates: Requirements 26.9, 26.10, 26.20**

  - [ ]* 26.20 Write property test for the afterstate-value artifact
    - `packages/learned/src/artifact/afterstateValue.test.ts`, fast-check, defect table of Requirement 25 criterion 3, and the policy-value artifact still loading
    - **Property 48: The afterstate-value artifact round trips, defects are rejected, and the old kind still loads**
    - **Validates: Requirements 25.3, 25.5, 25.6, 25.8, 25.9, 29.7**

  - [ ]* 26.21 Write property test for lookahead self-play
    - `tools/training/rl/tests/test_lookahead_selfplay.py`, CPU, board 9, 1 block x 8 channels
    - **Property 49: Lookahead self-play records are valid, independent of batch composition and reproducible**
    - **Validates: Requirements 26.3, 26.7, 26.8, 26.18**

  - [x] 26.22 Write the loader, configuration and trainer smoke tests
    - Loader tests for the kind `afterstate-value` (valid artifact, each defect rejected with its reason, fallback to Bob) and for the policy-value artifact of `rl-bot` still loading and choosing the policy chooser; client dispatch test with an injected afterstate model
    - `tools/training/rl/tests/test_lookahead_config.py`: each new field named in its validation error, defaults, resume refusal and acceptance, the old `policy` trainer path unchanged
    - `tools/training/rl/tests/test_lookahead_trainer.py`: one CPU iteration (2 games, short game limit, 1 block x 8 channels), log line fields, exported artifact loads through the TypeScript loader and plays a legal move, a warm start run on a tiny game count and skipped on resume
    - _Requirements: 25.3, 25.4, 25.5, 25.6, 26.1, 26.2, 26.13, 26.14, 26.15, 26.17, 28.5, 29.7, 29.8_

  - [x] 26.23 Run the latency benchmark for the lookahead RL Bot
    - Run `npm run arena -w tools/training` latency mode on a lookahead artifact with the default network and 32 candidates, record the median and the 95th percentile against the 100 ms target and the 300 ms ceiling and the Reference_Machine; if over budget, apply the levers of the design (fewer candidates, 12 channels, or a recorded budget of at most 300 ms) and record the choice
    - _Requirements: 24.13, 24.14, 24.15, 29.9_

  - [x] 26.24 Run the 10-minute CUDA acceptance check and a quick Arena
    - Train with `trainer` "lookahead" for `trainingBudgetSeconds` 600 in a new checkpoint directory (`tools/training/checkpoints/rl-bot-v3-accept`), print the value loss of the first and of the last three iterations, the mean chosen value, the short-game fraction, the white win share and the positions per second, then run a quick Arena of at most 20 games against Do Better Bob and at most 20 against Proliferator on the exported artifact; keep the numbers for the README. The numbers are evidence, not a guarantee of the strength bars
    - _Requirements: 29.10_

  - [x] 26.25 Update the README
    - `tools/training/README.md`: "Train the lookahead RL Bot" section with the fresh checkpoint directory (for example `tools/training/checkpoints/rl-bot-v3`), the train command, install into `packages/client/public/models/rl-bot`, evaluate with the Arena, finalize; the measured numbers of the Introduction (old loss, bounded loss, white win share, Evo Bot results), the throughput table and gate result of task 26.3, the latency numbers of task 26.23 and the acceptance numbers of task 26.24; the `trainer` and `lookahead` fields; the warm start trade-off; that the old policy trainer and the shipped policy-value model remain available
    - _Requirements: 29.11_

- [x] 27. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 28. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties from the design
- Unit tests validate specific examples and edge cases
- Default configuration values always come from the Engine `DEFAULT_CONFIG`, never a literal activation turn
- Tasks 20 and 21 were added for requirement 22 (seeded openings); the Opening_Library itself is generated by a manual run described in the README
- Tasks 23 to 25 were added for requirement 23 (bounded policy loss), after the first full run collapsed; completed tasks 1 to 22 are unchanged
- Task 23.10 reports measured numbers from a 10-minute diagnostic run; it does not guarantee that the strength bars are reached
- Tasks 26 to 28 were added for requirements 24 to 29 (lookahead RL Bot, afterstate value player); completed tasks 1 to 25 are unchanged except that the title of task 25 is now a plain checkpoint
- Task 26.4 is a gate: it stops after the throughput measurement of task 26.3 and reports to the user before the trainer self-play loop (26.11) is built
- Tasks 26.23 and 26.24 run measurements and report numbers; they do not guarantee that the strength bars are reached
- Training runs, Arena runs on the Reference_Machine and committing trained artifacts are manual steps described in the README

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1"] },
    { "id": 1, "tasks": ["1.2"] },
    { "id": 2, "tasks": ["1.3", "1.4", "2.1"] },
    { "id": 3, "tasks": ["2.2", "2.3"] },
    { "id": 4, "tasks": ["2.4", "3.1"] },
    { "id": 5, "tasks": ["3.2", "3.3"] },
    { "id": 6, "tasks": ["3.4"] },
    { "id": 7, "tasks": ["4"] },
    { "id": 8, "tasks": ["5.1"] },
    { "id": 9, "tasks": ["5.2", "5.3"] },
    { "id": 10, "tasks": ["5.4", "5.5"] },
    { "id": 11, "tasks": ["5.6", "5.7", "5.8"] },
    { "id": 12, "tasks": ["5.9", "5.10"] },
    { "id": 13, "tasks": ["5.11", "5.12"] },
    { "id": 14, "tasks": ["5.13", "5.14"] },
    { "id": 15, "tasks": ["5.15"] },
    { "id": 16, "tasks": ["6"] },
    { "id": 17, "tasks": ["7.1", "7.3"] },
    { "id": 18, "tasks": ["7.2", "7.4", "7.5"] },
    { "id": 19, "tasks": ["7.6", "7.7", "7.8", "7.9", "7.10"] },
    { "id": 20, "tasks": ["7.11"] },
    { "id": 21, "tasks": ["8"] },
    { "id": 22, "tasks": ["9.1"] },
    { "id": 23, "tasks": ["9.2"] },
    { "id": 24, "tasks": ["9.3"] },
    { "id": 25, "tasks": ["9.4"] },
    { "id": 26, "tasks": ["9.5", "10.1"] },
    { "id": 27, "tasks": ["10.2"] },
    { "id": 28, "tasks": ["10.3", "10.4"] },
    { "id": 29, "tasks": ["10.5"] },
    { "id": 30, "tasks": ["10.6"] },
    { "id": 31, "tasks": ["10.7"] },
    { "id": 32, "tasks": ["10.8", "10.9", "10.10", "10.11"] },
    { "id": 33, "tasks": ["10.12"] },
    { "id": 34, "tasks": ["11"] },
    { "id": 35, "tasks": ["12.1", "13.1", "13.2"] },
    { "id": 36, "tasks": ["12.2", "13.3", "13.4"] },
    { "id": 37, "tasks": ["12.3", "13.5"] },
    { "id": 38, "tasks": ["12.4", "13.6", "13.7"] },
    { "id": 39, "tasks": ["13.8"] },
    { "id": 40, "tasks": ["14"] },
    { "id": 41, "tasks": ["15.1"] },
    { "id": 42, "tasks": ["15.2", "15.3"] },
    { "id": 43, "tasks": ["15.4", "15.5"] },
    { "id": 44, "tasks": ["15.6", "15.7", "15.8"] },
    { "id": 45, "tasks": ["16"] },
    { "id": 46, "tasks": ["17.1"] },
    { "id": 47, "tasks": ["17.2", "17.3"] },
    { "id": 48, "tasks": ["17.4"] },
    { "id": 49, "tasks": ["17.5"] },
    { "id": 50, "tasks": ["17.6", "17.7"] },
    { "id": 51, "tasks": ["18.1", "18.2"] },
    { "id": 52, "tasks": ["19"] },
    { "id": 53, "tasks": ["20.1"] },
    { "id": 54, "tasks": ["20.2", "20.3", "20.8"] },
    { "id": 55, "tasks": ["20.4", "20.5", "20.6", "20.9"] },
    { "id": 56, "tasks": ["20.7", "20.10", "20.11"] },
    { "id": 57, "tasks": ["20.12", "20.13", "20.14"] },
    { "id": 58, "tasks": ["20.15", "20.16", "20.17"] },
    { "id": 59, "tasks": ["21"] },
    { "id": 60, "tasks": ["22"] },
    { "id": 61, "tasks": ["23.1"] },
    { "id": 62, "tasks": ["23.2"] },
    { "id": 63, "tasks": ["23.3", "23.4"] },
    { "id": 64, "tasks": ["23.5", "23.8"] },
    { "id": 65, "tasks": ["23.6", "23.9"] },
    { "id": 66, "tasks": ["23.7"] },
    { "id": 67, "tasks": ["23.10"] },
    { "id": 68, "tasks": ["23.11"] },
    { "id": 69, "tasks": ["24"] },
    { "id": 70, "tasks": ["25"] },
    { "id": 71, "tasks": ["26.1"] },
    { "id": 72, "tasks": ["26.2", "26.5"] },
    { "id": 73, "tasks": ["26.3"] },
    { "id": 74, "tasks": ["26.4"] },
    { "id": 75, "tasks": ["26.6", "26.10"] },
    { "id": 76, "tasks": ["26.7", "26.9", "26.11"] },
    { "id": 77, "tasks": ["26.8", "26.12"] },
    { "id": 78, "tasks": ["26.13"] },
    { "id": 79, "tasks": ["26.14", "26.15", "26.16", "26.17", "26.18", "26.19", "26.20", "26.21", "26.22"] },
    { "id": 80, "tasks": ["26.23"] },
    { "id": 81, "tasks": ["26.24"] },
    { "id": 82, "tasks": ["26.25"] },
    { "id": 83, "tasks": ["27"] },
    { "id": 84, "tasks": ["28"] }
  ]
}
```
