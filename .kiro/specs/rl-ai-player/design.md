# Design Document

## Overview

This feature adds two learned computer players, "RL Bot" (`rl-bot`) and "Evo Bot" (`evo-bot`), next to the three existing ones. Both are trained offline on 19x19 and shipped as static model artifacts that the AI worker loads on first use. Everything the browser needs is small and dependency-free: a TypeScript forward pass for the RL Bot network, and a TypeScript one-ply evaluator for Evo Bot.

The existing player plumbing is already generic over `PlayerId` (`GameController`, `SpectatorController`, `LocalStore`, `GameUI` all iterate `PLAYER_IDS`), as the `proliferator-ai` design established. Two things are new and not a pure data change:

1. **Loading is asynchronous.** `handleAIRequest` in `ai/search.ts` is synchronous, and the worker replies one message per request in FIFO order (`createWorkerAI` pairs replies with a queue). A learned player must fetch a model first. The design keeps `handleAIRequest` synchronous and adds `handleAIRequestAsync`, plus a serial runner in the worker that keeps replies in request order.
2. **Responses can carry a fallback report.** `AIResponse` gains an optional `fallback` field. The two controllers turn it into the notice that Requirement 10.4 and 11.4 ask for.

RL Bot self-play runs on the GPU. A Python port of the Engine rules (`pyengine`) holds many games as tensors, so one batched network forward pass on the GTX 1660 evaluates every active game per ply, and no Node subprocess is needed in the main training loop. The TypeScript Engine stays the source of truth. The port is tied to it by golden vectors that a TypeScript script generates, by seeded differential tests, and by a startup conformance check that refuses to start self-play on a mismatch. The Node self-play path remains as a reference and fallback backend, and the Arena always evaluates on the TypeScript Engine.

Training, evaluation and labeling live outside the client bundle. Code that the trainers and the browser must agree on (position encoding, features, artifact format, checksum, inference) lives in one new workspace package, `@go-life/learned`, imported by the client and by the training tools, so the "same shared code" rule in Requirement 8.3 holds by construction.

**Update: lookahead RL Bot.** After two measured policy-gradient runs that did not produce a competitive player (see section 11), RL Bot gains a second model kind, `afterstate-value`. The lookahead RL Bot applies each candidate move with the Engine and ranks the results with a small value network, in the manner of Evo Bot's one-ply search. The earlier policy-value network, trainer and artifact stay available, and the manifest kind selects the chooser. Section 11 describes the move choice, the network, the artifact, the trainer, the throughput measurement and the optional warm start.

### Design decisions

| Decision | Choice | Rationale |
| --- | --- | --- |
| Where shared code lives | New workspace package `packages/learned` (`@go-life/learned`). It depends only on `@go-life/engine`. | The trainers (Node) and the browser must run identical encoding, feature and inference code. Importing from `packages/client/src` into tooling would pull in DOM-typed code. A workspace package is bundled by Vite and adds no external runtime dependency (Requirement 9.6). |
| Sync vs async dispatch | `handleAIRequest` stays synchronous and reads an already-loaded model from a `ModelRegistry`. New `handleAIRequestAsync` awaits `registry.ensure(player)` for learned players, then calls the sync function. | Existing tests and the three existing players are untouched. The sync core is easy to test with an injected registry. |
| Reply ordering | `ai.worker.ts` runs requests through a serial promise chain. | `createWorkerAI` matches replies to requests by FIFO order. An async handler could otherwise reorder replies after an undo or a slow first load. |
| Fallback | Learned code returns `{ kind: 'fallback', reason }`. The client dispatch then plays `bobBestAction` with `createRng(seed)`, the same call as for Bob. | The learned package has no dependency on Bob. "Same move as Bob for the same state and seed" is then true by construction. |
| Checksum | Hand-written SHA-256 in `@go-life/learned` (about 60 lines), checked against `node:crypto` in tests. | `crypto.subtle` exists only in secure contexts, so a LAN `http://` dev session would fail every load. A TS version works everywhere, is synchronous, and also runs in Node. |
| RL inference arithmetic | Weights stay Float32 in the file. The forward pass stores activations in `Float64Array` and accumulates in double precision. | Makes the 1e-5 export/load round trip (Requirement 9.14) hold with a large margin against a float64 PyTorch reference, at a small speed cost. |
| Batch norm | Used in training, folded into conv weights and biases at export. | The browser network then has only conv, ReLU, add and dense layers. |
| Pass handling | Pass is allowed only from turn `passMinTurn` (stored in the RL manifest, default 60) or when no placement is legal. Trainer and browser use the same rule. | A fresh network that passes at turn 2 ends games instantly and teaches nothing. Using the same rule at inference avoids an untrained pass logit throwing games away. |
| Legality for RL Bot | Scores are ranked and `applyAction` is called lazily down the ranking. Occupied points are masked from the board for free. | `legalMoves` costs one `applyAction` per empty point. Lazy checking costs a handful in practice and gives exactly the masked argmax. |
| Evo Bot candidates | Candidate ring of radius 2 around stones, ranked by a cheap proxy and capped at `maxCandidates` (default 80). Pass is always evaluated. The cap is stored in the manifest and used during evolution. | One `applyAction` plus feature extraction per candidate may cost 0.3 to 0.5 ms on 19x19, so 361 candidates would exceed 100 ms. Requirement-level latency ceiling is up to 300 ms with a cap as the mitigation. The evolved weights are trained under the same cap, so behavior matches. |
| Terminal positions in Evo Bot | The evaluator returns ±1e9 (or 0) when the candidate ends the game, like Bob's `WIN_SCORE` / `LOSS_SCORE`. Otherwise it is the dot product. | A linear score cannot express "this pass loses the game". Same convention as Bob and Proliferator. |
| Parallelism | RL Bot self-play: one `GameBatch` of tensors on the selected device, many games per forward pass. Evo Bot, the Arena and the Node reference self-play: Node `worker_threads` pools (the "worker processes" of the requirements). | Batching moves network inference to the GPU. Evo Bot and the Arena need the TypeScript Engine and are CPU-bound by design, so thread pools stay there. |
| Python engine port | New package `tools/training/rl/pyengine`, a tensor implementation of placement, captures, suicide, positional superko, Life generation, scoring and legal masks for a batch of games. | Self-play is dominated by network inference at 19x19. Batched inference on the GPU needs the game state next to the network, so the rules must run in Python. A port is the only way to avoid a CPU/GPU round trip per ply. |
| Keeping the port correct | The TypeScript Engine is the source of truth. A generator script writes golden vectors from it. `pyengine` is checked against them, against seeded differential games, and at trainer startup. | Two implementations of the rules can drift. Exact equality on a large, targeted and random corpus, run in CI, is the control. A tensor port with a different structure from the TS code must pass the same corpus. |
| Rules arithmetic | Integer and boolean tensors only, no randomness in `pyengine`. | Rules give identical results on CPU and GPU. Only network floating point can differ between devices. |
| Self-play backends | `python-batched` (default) and `node-reference` (the previous Node path, kept as a reference and fallback). Both write the same replay record format. | A second backend provides a cross-check of the data and a fallback if the port is found to be wrong or too slow. |
| Encoder in Python | `pyengine.encode` builds the `enc-v1` planes from batch tensors. It is verified bit for bit against `@go-life/learned` golden vectors. | The browser feeds `expandPacked` output to the network. Python training inputs must equal it exactly. |
| Superko in a batch | Each game keeps a table of 128-bit Zobrist position hashes. A candidate is rejected when its hash is in the table, and a conformance check compares accept/reject with exact board-key comparison on the golden games. | Exact board keys per game per ply are too large for the GPU. A 128-bit hash makes a false positive negligible, and the golden corpus detects any disagreement. |
| Randomness in trainers | No hidden mutable generators. Every random stream is derived from `deriveSeed(masterSeed, ...integers)` (a 32-bit integer mix) and is a `Mulberry32` generator. | Results do not depend on worker count (Requirements 6.13, 7.9), and resume equals an uninterrupted run (6.16, 7.15) without saving generator state for self-play and evolution. |
| Experimental flag | Exporters write `experimental: true`. `finalize` rewrites it from the committed evaluation report, only when the report names the same weight checksum. | Matches Requirement 16.7: no report means experimental. The weight checksum does not cover the manifest, so flipping the flag keeps the checksum. |
| Seeded openings | A share of RL self-play games starts from Opening_Positions taken from seeded Proliferator-versus-Proliferator games (optionally Bob-versus-Proliferator). The share decays over iterations. | Measured: untrained self-play from the empty board ends at ply 17 on average (all stones die at the first Life generation at turn 15, lone stones recreate the empty board and superko rejects them, both sides pass, White wins by komi). Proliferator games run about 241 plies with about 40 stones. Option 2 chosen by the user. |
| Opening storage | Move lists from `newGame`, not boards. The Python loader replays them through `pyengine` once at start and caches the states. | Positional superko depends on every earlier position. A board snapshot has no history, so a snapshot could allow repetitions that the real game forbids. Replaying also exercises the engine port on realistic games. |
| Opening choice and RNG | One Mulberry32 stream per game keyed by `deriveSeed(seed, iteration, gameIndex, OPENING_TAG)`. Draw 1 decides opening or empty board, draw 2 picks the position. The move sampling streams are untouched. | A game's choice does not depend on batch composition, and `openingShare = 0` leaves every sample equal to the current behavior. |
| Sample semantics with openings | Only Network_Plies are recorded. The temperature schedule counts Network_Plies. The pass rule and `maxTurns` use the Engine turn number. | The network must not be trained on Proliferator moves as if it had chosen them. `passMinTurn` and `maxTurns` are rules of the game and the browser uses the Engine turn. |
| Stale libraries | The library header holds the `engineVersion` hash of the golden `meta.json`. A mismatch refuses to start. The agent version is informational only. | A changed Engine can make a stored move list illegal or change its position. A changed agent still produces legal positions. |

### Interpretations and caveats

- **Realistic expectations for GPU self-play.** With the Python port, the network forward pass for a whole `GameBatch` is one GPU call. For the default network (4 blocks, 32 channels, about 28 million multiply-adds per 19x19 position) a batch of 256 positions costs roughly 7 billion multiply-adds per ply, which is a few tens of milliseconds on a GTX 1660 in fp32 (about 5 TFLOPS peak, much less in practice). Rules stepping then competes with inference. The flood-fill group and liberty computation, the superko check and the Life generation are the heavy tensor operations, and each can cost as much as the forward pass if written naively. The design therefore expects a clear speedup over Node self-play only if the rules are vectorized well, and it reports Phase_Times (inference, engine stepping, sample writing, training) in every iteration so the real split is visible. The estimates here are unmeasured. A timed sample at startup and the optional backend comparison measure them.
- **Risks of the port.**
  - *VRAM.* 6 GB must hold the network, optimizer state, the training batch activations and the `GameBatch` tensors (boards, hash tables, flood-fill scratch, inference activations). The default width is chosen against a memory estimate, and a configuration over the limit exits at startup (Requirement 6, criterion 31).
  - *Vectorization complexity.* Group capture is a connected-component problem on a 19x19 grid. The design uses iterative label propagation with a bounded number of iterations (a group on 19x19 can need up to 361 steps in a worst-case snake, so the loop runs until no label changes for any game in the batch), which makes the cost data dependent. Life generation is a 3x3 neighbor count and is cheap. Superko needs a per-game hash set. Legal mask computation for all 361 points requires one capture and liberty evaluation per candidate and is replaced in self-play by lazy checking of the sampled move, with the full mask computed only for conformance tests (`legal_mask_full`).
  - *Determinism across GPU and CPU.* The rule arithmetic is integer, so rules agree across devices. Network inference uses floating point, so cuDNN algorithm choice and CPU versus GPU can change a logit by a few ulps and flip a sampled move. Deterministic reproducibility is therefore guaranteed in CPU mode only (as already stated). GPU runs are best effort.
  - *Conformance drift.* The port may have a bug that the golden corpus does not expose. The corpus has targeted cases and thousands of random games, the differential test runs in CI with more games, and the Arena evaluates the shipped artifact on the TypeScript Engine, so a rules bug would surface as lower strength but could not break the shipped game.
  - *Python slower than Node per game.* On small batches, the Python port may be slower than the TypeScript Engine. The backend comparison in the startup report lets the user choose `node-reference`.
- **Strength targets are goals.** REINFORCE-style training with a small network and a 4-hour budget may not reach the bars. The experimental label and the committed report are how the design handles that, as the requirements allow.
- **Features are not linearly independent.** For example, own piece count equals own surviving plus born minus lost pieces plus a constant. The evolution does not need independence, and the table keeps the quantities that the requirements name.
- **Why self-play needs seeded openings (measured).** With an untrained network, 19x19 self-play games from the empty board end at ply 17 on average. The scattered stones all die at the first Life generation (turn 15, the `DEFAULT_CONFIG` activation turn), a lone stone on an empty board dies and recreates the empty board so positional superko rejects the placement, both sides pass, and White wins by komi. Almost every game has the same result and only a few dozen positions. Proliferator-versus-Proliferator games run about 241 plies on average with about 40 stones at the end, so they are structured. Section 9 starts a decaying share of self-play games from positions of such games. The share is a training-data fix and does not change the rules, the shipped player, Evo Bot or the Arena. A risk is distribution shift: the network sees Proliferator-style positions early and its own style later, which the decay schedule and the floor are meant to limit. The numbers above were measured on the current engine and agents and are recorded in the README.
- **Timing figures in this document are estimates.** The Arena latency benchmark and the trainers' timed samples produce the real numbers.

## Architecture

### Runtime

```mermaid
flowchart LR
  UI["GameUI setup form and labels"] -->|"opponent / spectatorPlayers"| Main["main.ts"]
  Main --> GC["GameController"]
  Main --> SC["SpectatorController"]
  Main -->|"fetch manifest.json only"| Info["modelInfo.ts: experimental flag and supportedSizes"]
  Info --> Labels["playerLabels.ts"]
  Labels --> UI
  GC -->|"AIRequest + player"| AIC["AIClient / Worker"]
  SC -->|"AIRequest + player per side"| AIC
  AIC --> W["ai.worker.ts: serial runner"]
  W --> HA["handleAIRequestAsync"]
  HA -->|"learned player"| Reg["ModelRegistry.ensure"]
  Reg -->|"fetch + verify"| Art["public/models/id/manifest.json + weights.bin"]
  HA --> H["handleAIRequest, sync"]
  H -->|"uct-mcts"| S["searchBestAction"]
  H -->|"do-better-bob"| B["bobBestAction"]
  H -->|"proliferator"| P["proliferatorBestAction"]
  H -->|"rl-bot or evo-bot"| LP["learnedAction"]
  LP -->|"model ready"| L["@go-life/learned: chooseRlMove / chooseEvoMove"]
  LP -->|"fallback reason"| B
  L --> E["Engine applyAction / legalMoves"]
  B --> E
```

### First request for a learned player

```mermaid
sequenceDiagram
  participant C as Controller
  participant W as Worker serial runner
  participant R as ModelRegistry
  participant F as fetch
  participant L as learnedAction
  participant B as bobBestAction
  C->>W: AIRequest{state, seed, player: rl-bot}
  W->>R: ensure(rl-bot)
  R->>F: manifest.json
  F-->>R: text
  R->>R: parse, format, kind, owner, size cap, encoding checks
  R->>F: weights.bin
  F-->>R: bytes
  R->>R: byte length, SHA-256, decode, architecture checks
  alt model ready and size supported
    W->>L: state, model, seed
    L-->>W: action (legal, via applyAction)
    W-->>C: AIResponse{action}
  else any failure or unsupported size
    W->>B: state, createRng(seed)
    B-->>W: action
    W-->>C: AIResponse{action, fallback:{player, reason}}
    C->>C: show notice once per player, reason and size
  end
```

### Model load state per learned player

```mermaid
stateDiagram-v2
  [*] --> Idle
  Idle --> Loading: first ensure
  Loading --> Ready: all checks pass
  Loading --> Failed1: fetch failed (attempt 1)
  Loading --> FailedFinal: integrity check failed
  Failed1 --> Loading: next request, retry once
  Loading --> FailedFinal: fetch failed (attempt 2)
  Ready --> Ready: reuse
  FailedFinal --> FailedFinal: cached failure, Bob fallback
```

The two learned players have independent state machines, so a failure of one leaves the other unchanged (Requirement 10.7).

### Offline pipelines

```mermaid
flowchart TB
  subgraph Shared["packages/learned (shared)"]
    ENC["encoding enc-v1"]
    FEAT["features feat-v1"]
    ART["artifact: manifest, sha256, loader, exporter"]
    INF["inference: conv net, heuristic evaluator, move choice"]
  end
  subgraph RL["RL Bot (tools/training/rl, all in one Python process on the GPU)"]
    PY["train.py: orchestrator"] --> SPB["batched_selfplay.py: GameBatch loop"]
    SPB -->|"encode batch"| PYE["pyengine: tensor rules + encoder"]
    PYE -->|"input tensor"| NET["PolicyValueNet forward on GPU"]
    NET -->|"masked policy, sample action"| SPB
    SPB -->|"actions"| PYE
    SPB -->|"samples, in memory"| REP["replay ring"]
    REP --> TR["training steps on GPU"]
    TR --> PY
    PY --> CK1["checkpoints/rl-bot/ckpt-N"]
    NODE["Node reference self-play (optional backend)"] -.->|"sample files"| REP
  end
  subgraph CONF["Conformance (TypeScript is the source of truth)"]
    GEN["golden generator: src/golden/generate.ts"] -->|"runs"| TSE["TS Engine + @go-life/learned encoder"]
    GEN --> GV["fixtures/golden/*.json"]
    GV --> CT["pytest conformance + startup check"]
    TSE --> DIFF["differential test: seeded games"]
    DIFF --> CT
  end
  CT -->|"gate"| PY
  PYE -. "must equal" .- TSE
  subgraph EVO["Evo Bot (tools/training/src/evo)"]
    EV["evolve.ts: population loop"] --> POOL["fitness games, worker_threads"]
    EV --> CK2["checkpoints/evo-bot/ckpt-N"]
  end
  PY -->|"final export"| PUB["packages/client/public/models/rl-bot"]
  EV -->|"final export"| PUB2["packages/client/public/models/evo-bot"]
  PUB --> AR["Arena + latency benchmark"]
  PUB2 --> AR
  AR --> REP["tools/training/reports/id.json + .md"]
  REP --> FIN["finalize: set experimental flag"]
  FIN --> PUB
  Shared -.-> NODE
  Shared -.-> EV
  Shared -.->|"golden vectors of encoder and artifact"| GEN
```

### RL iteration state machine (resumable at step granularity)

```mermaid
stateDiagram-v2
  [*] --> Start
  Start --> ExportNet: iteration i begins (conformance gate passed at run start)
  ExportNet --> SelfPlay: batch k of K
  SelfPlay --> SelfPlay: GameBatch finished, samples appended to replay, checkpoint if interval elapsed
  SelfPlay --> Train: all batches done
  Train --> Train: step s of S, checkpoint if interval elapsed
  Train --> IterationDone: S steps done
  IterationDone --> Checkpoint
  Checkpoint --> Start: i+1 and budget left
  Checkpoint --> FinalExport: budget used or iteration limit reached
  SelfPlay --> FinalExport: budget used after current batch
  Train --> FinalExport: budget used after current step
  FinalExport --> [*]
```

### Evolution generation

```mermaid
flowchart LR
  A["population g with fitness unknown"] --> B["schedule games: tournament rounds + Bob anchor games"]
  B --> C["play games in worker_threads, seeds from deriveSeed(seed, g, pairing)"]
  C --> D["fitness = mean game score"]
  D --> E["log stats, write checkpoint g"]
  E --> F{"last generation or budget used?"}
  F -->|yes| G["export best individual, exit 0"]
  F -->|no| H["elitism + tournament selection + uniform crossover + Gaussian mutation"]
  H --> A
```

## Components and Interfaces

### 1. Player registry and dispatch (client)

**`ai/players.ts` (changed).**

```ts
export type PlayerId = 'uct-mcts' | 'do-better-bob' | 'proliferator' | 'rl-bot' | 'evo-bot';
export const PLAYER_IDS: readonly PlayerId[] = ['uct-mcts', 'do-better-bob', 'proliferator', 'rl-bot', 'evo-bot'];
export const PLAYER_NAMES: Record<PlayerId, string> = {
  'uct-mcts': 'UCT MCTS', 'do-better-bob': 'Do Better Bob', proliferator: 'Proliferator',
  'rl-bot': 'RL Bot', 'evo-bot': 'Evo Bot',
};
export type LearnedPlayerId = 'rl-bot' | 'evo-bot';
export const LEARNED_PLAYER_IDS: readonly LearnedPlayerId[] = ['rl-bot', 'evo-bot'];
export function isLearnedPlayer(id: PlayerId): id is LearnedPlayerId;
```

`isPlayerId` and `resolvePlayer` need no code change. Appending to `PLAYER_IDS` gives the required order in every `<select>` because `GameUI.playerSelect` iterates `PLAYER_IDS`.

**`ai/playerLabels.ts` (new).** One module-level store, in the style of the existing `sessionMoveDelay` in `SpectatorController`.

```ts
export interface PlayerModelInfo { experimental: boolean; supportedSizes: readonly number[] }
export function setPlayerModelInfo(id: LearnedPlayerId, info: PlayerModelInfo | null): void;
export function getPlayerModelInfo(id: PlayerId): PlayerModelInfo | null;
export function playerLabel(id: PlayerId): string;            // "RL Bot" or "RL Bot (experimental)"
export function onPlayerLabelsChange(fn: () => void): () => void;
export function supportedSizesOf(id: PlayerId): readonly number[] | null; // null = every size
export function setupNote(id: PlayerId, size: number): string | null;
export function fallbackNotice(player: LearnedPlayerId, reason: FallbackReason, size: number): string;
```

- `playerLabel` returns the plain name unless the player is learned and its info says `experimental: true`. Before any info is known it returns the plain name, so existing UI tests keep passing.
- `setupNote(id, size)` returns `"<Name> plays on 19x19 only, uses Do Better Bob moves on this board"` when `size` is not in the supported sizes (Requirement 11.5). For sizes `[9, 13]` the phrase reads "plays on 9x9 and 13x13 only". It returns `null` for non-learned players and supported sizes. Without manifest info the supported list defaults to `[19]`.
- `fallbackNotice` names the player, states that a fallback move was used and names "Do Better Bob". For `unsupported-size` it also names the board size (`"RL Bot plays 19x19 only. Do Better Bob chose this move on the 13x13 board."`). For load failures: `"RL Bot could not use its model (checksum mismatch). Do Better Bob chose this move."`

**`ai/learned/modelInfo.ts` (new, main thread).** `loadModelInfo(id, fetchText)` fetches only `models/<id>/manifest.json` (a few hundred bytes), validates it with the shared strict `parseManifest`, and returns `{ experimental, supportedSizes }` or `null` on any failure. `main.ts` calls it for both learned players at startup, stores the result with `setPlayerModelInfo`, and the UI re-renders labels through `onPlayerLabelsChange`. The weights are never fetched on the main thread (Requirement 14.4). The worker verifies the full artifact independently; the flag shown is the same file's flag.

**`ai/search.ts` (changed).**

```ts
export type FallbackReason =
  | 'fetch-failed' | 'parse-failed' | 'format-version' | 'kind-mismatch' | 'owner-mismatch'
  | 'size-cap' | 'byte-length' | 'checksum' | 'encoding-version' | 'feature-set'
  | 'weight-length' | 'architecture' | 'unsupported-size' | 'non-finite' | 'not-loaded' | 'internal-error';

export interface FallbackReport { player: LearnedPlayerId; reason: FallbackReason; size: number }
export type AIResponse = { action: Action; fallback?: FallbackReport };   // optional field, backward compatible

export function handleAIRequest(req: AIRequest, now?: () => number, registry?: ModelRegistry): AIResponse;
export function handleAIRequestAsync(req: AIRequest, now?: () => number, registry?: ModelRegistry): Promise<AIResponse>;
```

`handleAIRequest` gains one branch. Existing branches are unchanged:

```ts
const player = resolvePlayer(req.player);
if (player === 'do-better-bob') ...                      // unchanged
if (player === 'proliferator') ...                        // unchanged
if (isLearnedPlayer(player)) return learnedAction(player, req.state, seed, registry ?? defaultRegistry());
return { action: searchBestAction(req.state, options) };  // uct-mcts and unknown
```

The existing `try/catch` returning `pass` still wraps everything (Requirement 5.4). An unknown id resolves to UCT MCTS (5.3).

`handleAIRequestAsync` is `async`: if the resolved player is learned and the game is `playing`, it awaits `registry.ensure(player)` (which never rejects; it resolves to a status) and then returns `handleAIRequest(...)`. Any thrown error returns `{ action: pass }`.

**`ai/learned/learnedAction.ts` (new).**

```ts
export function learnedAction(player: LearnedPlayerId, state: GameState, seed: number, registry: ModelRegistry): AIResponse;
```

1. `state.status !== 'playing'` returns `pass` with no fallback (12.5).
2. `registry.peek(player)`: `failed` returns Bob's move with the failure reason; `idle` or `loading` returns Bob's move with `not-loaded`.
3. If `!model.manifest.supportedSizes.includes(boardSize)`, return Bob's move with `unsupported-size`.
4. Otherwise call `chooseRlMove` or `chooseEvoMove` from `@go-life/learned` with `new Mulberry32(seed)`. A `{ kind: 'fallback' }` result (all scores non-finite) returns Bob's move with `non-finite`. A thrown error returns Bob's move with `internal-error`.
5. Last guard: `applyAction(state, action).ok` must be true, else Bob's move with `internal-error` (Requirement 12.2).

Bob's move is `bobBestAction(state, { rng: createRng(seed) })`, the same call `handleAIRequest` makes for Bob (Requirements 10.1 to 10.3, 11.3). `learnedAction` imports `bob.ts` and `createRng` is passed in by `search.ts` to avoid a value import cycle (`bob.ts` only has type imports from `search.ts`). Neither the current state nor the Engine is mutated (12.6).

**`ai/learned/modelRegistry.ts` (new).**

```ts
export type ModelStatus =
  | { state: 'idle' } | { state: 'loading' }
  | { state: 'ready'; model: LoadedModel }
  | { state: 'failed'; reason: FallbackReason; detail: string; attempts: number };

export class ModelRegistry {
  constructor(source: (player: LearnedPlayerId) => ArtifactSource, maxAttempts = 2);
  peek(player: LearnedPlayerId): ModelStatus;
  ensure(player: LearnedPlayerId): Promise<ModelStatus>;   // never rejects
}
```

- `ensure` shares one in-flight promise per player, so a second request during loading waits for the same load (Requirement 9.5: "once").
- A `fetch-failed` result is retried on a later `ensure` call, at most once more (`attempts < maxAttempts`). Integrity failures (checksum, version, owner and the rest) are deterministic and cached on the first failure. After the last attempt the failure is cached for the page session (10.5).
- Each player has its own entry in a `Map`, so one player's failure never touches the other (10.7).
- `defaultRegistry()` builds a registry whose `ArtifactSource` fetches `${import.meta.env.BASE_URL}models/<id>/<file>`. Tests inject an in-memory source.

**`ai/ai.worker.ts` (changed).**

```ts
let chain: Promise<void> = Promise.resolve();
scope.onmessage = (e) => {
  chain = chain.then(async () => {
    let res: AIResponse;
    try { res = await handleAIRequestAsync(e.data); } catch { res = { action: { type: 'pass' } }; }
    scope.postMessage(res);
  });
};
```

Exactly one reply per request, in request order, for every player. The serial runner is a small exported helper (`createSerialRunner`) so that tests can drive it without a `Worker`.

**Controllers.**

- `GameController.maybeRequestAI`: `finish(res.action)` becomes `finish(res.action, res.fallback)`. When `res.fallback` is set, emit `{ type: 'notice', message: fallbackNotice(...) }` once per key `player:reason:size` per game (a `Set` cleared in `startNew` and `restore`). Without this, a 19x19 game with a broken model would emit 150 identical notices.
- `GameController.applyComputer` and `SpectatorController.requestAI`: `PLAYER_NAMES[x]` becomes `playerLabel(x)`.
- `SpectatorController.requestAI`: same fallback notice handling with its own `Set`, cleared in `begin`.
- The existing request timeout (`budget + 1500 ms`, so 4500 ms by default) already exceeds the first-move limit of 2500 ms plus the latency budget (Requirement 14.9). A load that outlives the timeout produces the existing random-move fallback for that one turn, and later requests find the model loaded.

**`controller/LocalStore.ts`**: no code change. `opponent: resolvePlayer(d.opponent)` already round-trips the two new ids, resolves unknown ids to UCT MCTS, and treats saves without an opponent as the default (Requirement 4).

**UI (`ui/GameUI.ts`, `main.ts`).**

- Every `PLAYER_NAMES[...]` use in `GameUI.ts` (option text, spectator "Black:" and "White:" lines, thinking text) and in `main.ts` (`opponentName`) becomes `playerLabel(...)`.
- `GameUI` subscribes with `onPlayerLabelsChange` and rewrites the `textContent` of the three player selects' options, and calls `refreshPlayerNotes()`.
- `refreshPlayerNotes()` writes `setupNote(selectedId, Number(sizeField.value))` into one `<p class="gl-player-note" role="status">` after the opponent select and one after each spectator select. It runs from `syncForm`, which is already bound to the form `change` event. The board size field is the existing `size` entry of `FIELDS`. The default size selection is not touched (Requirement 11.6).

### 2. Shared package `@go-life/learned`

```
packages/learned/
  package.json            name @go-life/learned, main ./src/index.ts, depends on @go-life/engine
  src/
    constants.ts          LATENCY_BUDGET_MS=100, SIZE_CAP_BYTES, ARCH_LIMITS, WIN/LOSS/DRAW scores
    rng.ts                Mulberry32 (get/set state), deriveSeed(...ints)
    sha256.ts             sha256Hex(bytes)
    artifact/
      manifest.ts         ModelManifest types, serializeManifest, parseManifest, validateManifest
      layers.ts           LayerSpec, tensorSpecs(layer), weightCount(layers), validateArchitecture
      weights.ts          decodeWeights, encodeWeights (Float32 little-endian)
      loader.ts           loadArtifact(source, expected) -> LoadedModel | LoadFailure
      exporter.ts         exportArtifact(...) used by trainers and tests
      source.ts           ArtifactSource, memorySource, fsSource
    encoding/
      enc-v1.ts           encodePacked, expandPacked, PLANES, PACKED_LAYOUT
    features/
      feat-v1.ts          FEATURE_TABLE (50 entries), extractFeatures
    net/
      policyValueNet.ts   buildPolicyValueModel(manifest, weights)
    heuristic/
      evaluator.ts        scoreFeatures, terminalScore
    players/
      select.ts           selectBest (masked, lazy, non-finite aware)
      rlMove.ts           chooseRlMove, sampleRlMove (self-play)
      evoMove.ts          chooseEvoMove, evoCandidates
    samples.ts            sample record layout, writeSamples, readSamples
  src/*.test.ts           vitest + fast-check
```

#### 2.1 Primitives

- `Mulberry32` is the same algorithm as `createRng` in `ai/search.ts`, with `getState()` and `setState()`. A test asserts both produce the same sequence for any seed.
- `deriveSeed(a, b, c, ...)` mixes unsigned 32-bit integers with a fixed avalanche function (a `murmur3` finalizer applied in sequence). It is a pure function used by both trainers.
- `sha256Hex(bytes: Uint8Array): string` is a straightforward FIPS 180-4 implementation.

#### 2.2 Position encoding `enc-v1` (RL Bot)

The encoding is a function of an Engine `GameState` and is color-relative: "own" is the side to move.

| Plane | Content | Packed as |
| --- | --- | --- |
| 0 | own stones | bit plane |
| 1 | enemy stones | bit plane |
| 2 | all ones (lets the network see the board edge through zero padding) | constant |
| 3 | 1 when Black is to move, else 0 | scalar 0 |
| 4 | 1 when `turnNumber >= lifeActivationTurn`, else 0 (Life will run on the coming move) | scalar 1 |
| 5 | `clamp((turnNumber - lifeActivationTurn) / 100, -1, 1)` | scalar 2 |
| 6 | `consecutivePasses / 2` | scalar 3 |
| 7 | own stones after one `lifeGeneration` of the current board | bit plane |
| 8 | enemy stones after one `lifeGeneration` of the current board | bit plane |

`ENC_V1_PLANES = 9`. Planes 7 and 8 give a three-by-three convolution a direct look at the Life outcome, which a small network would otherwise need depth to compute.

```ts
export interface PackedPosition { size: number; bits: Uint8Array; scalars: Float32Array } // 4 bit planes, 4 scalars
export function encodePacked(state: GameState): PackedPosition;
export function expandPacked(p: PackedPosition): Float32Array;   // C*N tensor, layout [plane][y][x]
export const PACKED_LAYOUT: ReadonlyArray<{ plane: number; kind: 'bits' | 'scalar' | 'ones'; index: number }>;
```

`expandPacked` is the only way a tensor is built in the browser. In the trainer there are two producers of the same tensor:

- **Python batched encoder** (`pyengine/encode.py`): builds the 9 planes directly from the batch tensors on the device (own and enemy stone masks, the constant plane, the scalars, and own and enemy stones after one Life generation computed by the `pyengine` Life step). It is a second implementation, so it is verified bit for bit against golden vectors that the TypeScript script writes by running `encodePacked` and `expandPacked` (see section 8). The `PACKED_LAYOUT` and `enc-v1` version are stored in the golden file and compared at startup.
- **Node reference self-play** writes `PackedPosition` values to sample files (about 215 bytes per sample), and the Python trainer expands them by reading `PACKED_LAYOUT` from the sample file header.

Both producers must give the same bytes for the same state, which Property 28 checks.

#### 2.3 Feature set `feat-v1` (Evo Bot)

`featureSetVersion` is `"feat-v1/L"` with `L` in 20 to 50. It selects the first `L` entries of `FEATURE_TABLE`. The weight vector length must equal `L`. The default is 32.

`extractFeatures(pre, next, trace, action, L, out)` is a pure function of the state before the move, the state after full resolution (including Life), the Engine `TurnTrace`, and the action. `me` is `pre.toMove`. `N = size * size`. Counts are divided by `N` unless noted, so typical values fall in [0, 1].

| # | Name | Definition |
| --- | --- | --- |
| 0 | own_count | own stones on `next.board` |
| 1 | enemy_count | enemy stones on `next.board` |
| 2 | born_own | own points in `trace.born` |
| 3 | born_enemy | enemy points in `trace.born` |
| 4 | died_own | own stones in `trace.died` |
| 5 | died_enemy | enemy stones in `trace.died` |
| 6 | surv_own | own stones on `afterStep2` that did not die |
| 7 | surv_enemy | enemy stones on `afterStep2` that did not die |
| 8 | captured_by_placement | `trace.removedByGo.length` |
| 9 | own_groups | own group count, divided by `N / 4` |
| 10 | enemy_groups | enemy group count, divided by `N / 4` |
| 11 | own_liberties | sum over own groups of distinct liberties |
| 12 | enemy_liberties | same for the enemy |
| 13 | own_atari_stones | stones in own groups with exactly 1 liberty |
| 14 | enemy_atari_stones | same for the enemy |
| 15 | own_territory | `scoreArea(next).<me>.area` |
| 16 | enemy_territory | same for the enemy |
| 17 | own_center_proximity | sum over own stones of `1 - dist(center) / maxDist` |
| 18 | enemy_center_proximity | same for the enemy |
| 19 | is_pass | 1 for a pass, else 0 (not divided) |
| 20 | own_count_sq | `own_count²` |
| 21 | enemy_count_sq | `enemy_count²` |
| 22 | own_lost_after_life | own stones in `trace.removedByGoAfterLife` |
| 23 | enemy_lost_after_life | enemy stones in `trace.removedByGoAfterLife` |
| 24 | own_two_liberty_stones | stones in own groups with exactly 2 liberties |
| 25 | enemy_two_liberty_stones | same for the enemy |
| 26 | own_largest_group | largest own group size |
| 27 | enemy_largest_group | largest enemy group size |
| 28 | own_survive_next_gen | own stones of `next.board` that survive one more `lifeGeneration` |
| 29 | enemy_survive_next_gen | same for the enemy |
| 30 | own_born_next_gen | empty points that one more generation would give to me |
| 31 | enemy_born_next_gen | same for the enemy |
| 32 | own_min_liberties | smallest own group liberty count, capped at 4, divided by 4 (0 when no stones) |
| 33 | enemy_min_liberties | same for the enemy |
| 34 | own_edge_stones | own stones on the border |
| 35 | enemy_edge_stones | same for the enemy |
| 36 | own_frontier | empty points orthogonally adjacent to an own stone |
| 37 | enemy_frontier | same for the enemy |
| 38 | contested_empty | empty points adjacent to both colors |
| 39 | own_viable_density | own stones with 2 or 3 own Moore neighbors |
| 40 | enemy_viable_density | same for the enemy |
| 41 | move_center_proximity | center proximity of the placed point (0 for a pass) |
| 42 | move_friendly_neighbors | own Moore neighbors of the placed point, divided by 8 |
| 43 | move_enemy_neighbors | enemy Moore neighbors of the placed point, divided by 8 |
| 44 | move_group_liberties | liberties of the placed stone's group, capped at 8, divided by 8 |
| 45 | move_survived | 1 when the placed stone is on `next.board` |
| 46 | pass_x_turn | `is_pass * min(1, turnNumber / (2N))` |
| 47 | pass_x_territory_diff | `is_pass * (own_territory - enemy_territory)` |
| 48 | own_count_x_turn | `own_count * min(1, turnNumber / (2N))` |
| 49 | enemy_count_x_turn | `enemy_count * min(1, turnNumber / (2N))` |

The first 20 entries cover the quantities that Requirement 8.2 names (piece counts, liberties and groups, Life outcomes, territory, center proximity), so every allowed `L` includes them. The remaining entries add nonlinearity and move-local terms in priority order. `extractFeatures` writes into a caller-supplied `Float64Array`, so it allocates nothing per candidate except the group list from `findAllGroups`. `born_*`, `died_*`, and `lost_after_life_*` need the stone color of a point. `afterStep2` gives it for deaths. For `removedByGoAfterLife` the Life board is rebuilt with one `lifeGeneration(afterStep2)` call, but only when that list is non-empty.

The heuristic evaluator:

```ts
export function scoreFeatures(w: Float32Array, f: Float64Array): number; // sum in index order, double accumulation
export function terminalScore(next: GameState, me: Team): number | null; // ±WIN_SCORE, 0, or null when not ended
```

#### 2.4 Policy/value network

Architecture (fully convolutional, fixed by `LayerSpec`, shared by trainer and browser):

- `stem`: 3x3 conv `9 -> C`, ReLU.
- `res-block` x `B`: 3x3 conv `C -> C`, ReLU, 3x3 conv `C -> C`, add input, ReLU.
- `policy-head`: 1x1 conv `C -> 1` gives one logit per point. The pass logit is a dense `C -> 1` over the global average of the trunk output.
- `value-head`: concatenated global mean and max of the trunk (`2C`), dense `2C -> H` with ReLU (`H = 32`), dense `H -> 1`, `tanh`.

Defaults `B = 4`, `C = 32`: about 77,000 parameters, 308 KB, below the 1 MB cap. With 9 convolutions of 3x3 the receptive field is 19 points, so one forward pass sees the whole board. Nothing depends on the board size, so the same weights run on any size (the manifest still lists only 19).

```ts
export interface PolicyValueModel {
  readonly channels: number; readonly blocks: number;
  forward(input: Float32Array, size: number, opts?: { value?: boolean }):
    { logits: Float64Array /* size*size */; pass: number; value?: number };
}
export function buildPolicyValueModel(m: PolicyValueManifest, weights: Float32Array): PolicyValueModel;
```

Implementation notes that bear on the latency target:

- Weights are laid out `[ky][kx][cin][cout]` and activations `[y][x][c]` in a zero-padded `(size+2)²` buffer, so the inner loop runs over `cout` with no boundary branches.
- The loop skips zero input activations. The stem input is sparse, and ReLU outputs are often zero.
- Scratch buffers are allocated once per board size and reused.
- The value head is computed only when `opts.value` is true. The move choice skips it.
- Estimated cost: about 28 million multiply-adds per forward pass on 19x19. At roughly 0.5 to 1 billion per second in JavaScript that is 30 to 60 ms. The benchmark measures the real value.

#### 2.5 Move selection

```ts
export type Pick = { kind: 'action'; action: Action } | { kind: 'fallback'; reason: 'non-finite' };

// Descending order of score, ties kept together, legality checked lazily.
export function selectBest(
  scores: ArrayLike<number>, candidates: Int32Array | number[],
  isLegal: (candidate: number) => boolean, rng: Rng,
): number | null;
```

`selectBest` ignores non-finite scores, sorts the rest by descending score with the index as a stable tie order, finds the first legal candidate, collects the following candidates with exactly equal score that are also legal, and picks one with `rng` (Requirement 13.3). It returns `null` when no finite legal candidate exists.

`chooseRlMove(state, model, manifest, rng)`:

1. `status !== 'playing'` returns `pass`.
2. Encode, run one forward pass, build candidates from empty points (occupied points never appear).
3. `passAllowed = state.turnNumber >= manifest.policy.passMinTurn`. Pass joins the candidate list with its pass logit when allowed.
4. `selectBest` with `isLegal = p => applyAction(state, place p).ok`. When no placement is legal, pass is chosen even if `passAllowed` is false.
5. `null` from `selectBest` returns `{ kind: 'fallback', reason: 'non-finite' }`.

`sampleRlMove(state, model, manifest, rngStream, temperature)` is the self-play variant. It samples from `softmax(logits / temperature)` over the same masked candidate set, resampling after removing any sampled illegal point, so the distribution equals the masked softmax. It is deterministic given the rng stream.

`chooseEvoMove(state, weights, manifest, rng)`:

1. `status !== 'playing'` returns `pass`.
2. `evoCandidates(board, radius, maxCandidates)`: empty points within Chebyshev `radius` (default 2) of any stone, ranked by number of occupied Moore neighbors (descending), then distance to the center (ascending), then index. Truncated to `maxCandidates`. An empty board yields the point nearest the center.
3. For each candidate point and for pass: `applyAction(state, action)`. Rejected actions are skipped. For accepted ones the score is `terminalScore(next, me) ?? scoreFeatures(w, features)`.
4. Highest finite score wins, ties by `rng`. If no candidate was accepted, all remaining empty points are tried in index order (the cap should not turn a position with legal moves into a forced pass). If none, `pass`.
5. All scores non-finite returns `{ kind: 'fallback', reason: 'non-finite' }`.

Each `applyAction` result is used for both legality and scoring, so legality costs nothing extra.

#### 2.6 Artifact: manifest, loader, exporter

See Data Models for the manifest shape. `loadArtifact(source, expected)`:

```ts
export interface ArtifactSource {
  readText(name: string): Promise<string>;
  readBytes(name: string): Promise<Uint8Array>;
}
export interface LoadExpectation { player: LearnedPlayerId; kind: ModelKind; sizeCapBytes: number }
export type LoadResult = { ok: true; model: LoadedModel } | { ok: false; reason: FallbackReason; detail: string };
export function loadArtifact(source: ArtifactSource, expected: LoadExpectation): Promise<LoadResult>;
```

Check order, so that cheap checks run before the weight download:

1. Read `manifest.json` (error: `fetch-failed`). Parse and schema-validate (`parse-failed`).
2. `formatVersion` supported (`format-version`).
3. `kind` equals the requesting player's kind (`kind-mismatch`); `player` equals the requesting player (`owner-mismatch`).
4. `manifestBytes + weightBytes <= sizeCapBytes` of the requesting player (`size-cap`). The cap comes from the code constant for that player, not from the manifest, so a manifest cannot raise its own cap.
5. RL: `encodingVersion === 'enc-v1'` (`encoding-version`), layers pass `validateArchitecture` (`architecture`). Evo: `featureSetVersion` parses as `feat-v1/L`, `L` in 20 to 50 (`feature-set`), and `weightCount === L` (`weight-length`).
6. Read `weights.bin` (`fetch-failed`). Byte length equals `weightBytes` and equals 4 times the layer-derived or `weightCount` count (`byte-length`). SHA-256 equals `sha256` (`checksum`).
7. Decode to `Float32Array`, build the model, return `LoadedModel { manifest, model | weights }`.

`exportArtifact({ manifest-fields, weights, pretty })` writes both files with `serializeManifest`, computes `weightBytes` and `sha256` itself, enforces the size cap and architecture limits (the trainers exit non-zero with a message, Requirement 6.19), and returns the manifest. Python's exporter writes the same bytes: little-endian Float32 tensors concatenated in `tensorSpecs` order, then `hashlib.sha256`. A cross-language fixture proves the two agree.

### 3. Replay record and sample file format

The replay ring holds records with the fields below. With the default `python-batched` backend the ring lives in memory (and in `replay.bin` inside checkpoints) and no sample file is written during training. The `node-reference` backend writes the same records to files, and the trainer appends them to the ring, so both backends feed one training path. With the Python backend the ring stores the expanded bit planes as `uint8` arrays on the host (or on the device if VRAM allows), not the 9 float planes, to keep 200,000 samples near 43 MB.

One binary file per chunk (node-reference backend only): magic `GLSAMP1\0`, `uint32` header length, a JSON header, then fixed-size little-endian records. The header carries `formatVersion`, `encodingVersion`, `boardSize`, `PACKED_LAYOUT`, `bytesPerBitPlane` (46 for 361 points), and the record field list with byte offsets, so Python builds a `numpy` structured dtype from it with no hard-coded layout.

| Field | Type | Meaning |
| --- | --- | --- |
| `bits` | `uint8[4][46]` | planes 0, 1, 7, 8 |
| `scalars` | `float32[4]` | planes 3, 4, 5, 6 |
| `action` | `int16` | point index 0..360, or 361 for pass |
| `reward` | `int8` | +1, -1, 0 for the side to move |
| `temperature` | `float32` | sampling temperature used for this move |
| `flags` | `uint8` | bit 0: pass was allowed for this move |

About 215 bytes per record, so the 200,000-sample replay window is about 43 MB. Temperature and the pass flag are stored so that the policy loss is on-policy: it uses `log softmax(logits / temperature)` with pass masked when the flag is clear, exactly the distribution the move was sampled from. Occupied points are masked from planes 0 and 1.

### 4. RL training tooling

```
tools/training/
  package.json                @go-life/training (private workspace), tsx pinned, @types/node
  README.md                   run instructions for both trainers, arena, finalize
  rl/
    requirements.txt          pinned torch, numpy, pytest, hypothesis
    config.default.json
    train.py                  CLI and orchestrator
    config.py                 load and validate, exit non-zero naming the field
    model.py                  PolicyValueNet (with BatchNorm)
    export.py                 fold BatchNorm, write artifact via the shared format
    data.py                   replay ring, record dtype from header, batches
    checkpoint.py             atomic write, verify, resume
    batched_selfplay.py       GameBatch loop: encode, forward, mask, sample, step, record
    selfplay_node.py          node-reference backend: subprocess call to the Node CLI
    phase_times.py            timers with CUDA synchronization, per-iteration phase log
    conformance.py            startup gate: golden vectors check, refuses to start on mismatch
    pyengine/
      __init__.py
      board.py                neighbor tables, Zobrist keys, GameBatch tensor state
      groups.py               batched flood fill: labels, group size, liberties
      rules.py                place, capture, suicide, superko, pass, turn and game end
      life.py                 batched Life generation (Moore neighbor count)
      score.py                batched area scoring (flood fill of empty regions)
      legal.py                legal_mask_full (all points) and is_legal_lazy (sampled points)
      encode.py               enc-v1 planes from batch tensors
      reference.py            slow, readable single-game port used only to cross-check the tensor code
    tests/                    pytest: unit, golden conformance, differential, trainer tests
  src/
    golden/generate.ts        generates fixtures/golden/*.json from the TS Engine and @go-life/learned
    golden/cases.ts           targeted position builders for the golden corpus
    golden/games.ts           seeded complete games for the golden corpus
    golden/diff-server.ts     reads action sequences from stdin, prints TS Engine states (used by differential tests)
    selfplay/cli.ts           node-reference backend: node --import tsx; plays games, writes a sample file
    selfplay/game.ts          playGame(seed, gameIndex, net, config) -> samples
    selfplay/pool.ts          worker_threads pool
    evo/{config,operators,schedule,fitness,evolve,checkpoint,cli}.ts
    arena/{agents,match,pool,stats,report,latency,cli}.ts
    finalize.ts
    bars.ts
  fixtures/                   encoding, feature, artifact and net-parity fixtures
  fixtures/golden/            engine and encoder golden vectors (committed, generated by src/golden/generate.ts)
  reports/                    committed evaluation reports
  checkpoints/                git-ignored Training_Directory
  runs/                       git-ignored logs, nets, sample files
```

**Orchestration.** `train.py` owns the loop because the model, optimizer, self-play and replay live in one Python process. At start it runs the conformance gate (`conformance.py`, below). Per iteration it runs `selfplay.backend`:

- `python-batched` (default): `batched_selfplay.run(net, cfg, seed, iteration)` plays `gamesPerIteration` games as `ceil(gamesPerIteration / gameBatchWidth)` successive `GameBatch` runs, and appends all samples to the replay ring in memory. The current network is used directly in `eval()` mode under `torch.no_grad()`. No export or subprocess is needed in the loop.
- `node-reference`: exports the network with `export.py` into `runs/rl-bot/nets/iter-N/`, runs `node --import tsx src/selfplay/cli.ts --net ... --chunk-games 25 ...` per chunk, reads the sample file and appends to the ring. This path is also the cross-check of the exported artifact format.

Node is used by the main loop only in the `node-reference` backend. Elsewhere Node is used for the golden generator, for the Arena and for the Evo Bot trainer.

**Self-play on the GameBatch** (`batched_selfplay.run`):

- State: `GameBatch` holds `board [B,N] uint8`, `to_move [B]`, `turn [B]`, `passes [B]`, `status [B]`, `hash_table [B,T,2] uint64` (two 64-bit Zobrist halves for each past position, `T = maxTurns + 1`) and `n_hist [B]`. `B = gameBatchWidth` (default 128, chosen against the VRAM estimate).
- Per ply: (1) `enc = pyengine.encode(batch)` gives `[B,9,19,19]` float32 on the device for active games. (2) One forward pass `net(enc)` gives policy logits `[B,361]`, pass logit `[B]`. (3) Mask occupied points, mask pass when `turn < passMinTurn` (and unless no placement is legal). (4) Sample an action per game from `softmax(logits / temperature)` with a per-game generator stream (below). (5) `rules.step(batch, actions)` applies the action and returns an `accepted` mask. A game whose sampled placement is rejected (suicide, superko) has the point removed from its mask and is resampled in the next inner round, until accepted or no placement remains (then pass). This is the batched form of lazy legality checking and gives the masked-softmax distribution of `sampleRlMove`. (6) Record `(planes as uint8 bits and scalars, action, flags, temperature)` for each active game. (7) Finished games record their Reward for every position and, in `refill` mode, are replaced by a fresh game with the next game index. In `drain` mode the batch runs until all games finish.
- Per-game streams: random numbers for game `g` come from `torch.Generator` or numpy `Philox` streams keyed by `deriveSeed(masterSeed, iteration, gameIndex)` with a draw counter per game, so a game's samples do not depend on which other games share the batch (Requirement 20.3). On the GPU, per-game uniform draws are generated on the CPU as one `[B]` array from the per-game counters and moved to the device, which keeps sampling inputs device independent.
- Temperature: `tempEarly` for the first `tempMoves` plies (default 1.0 for 30) and `tempLate` after (default 0.5), same as the node-reference backend.
- Termination: two passes, or `maxTurns` plies (default 300), scored with `pyengine.score`. Reward is +1, -1 or 0 for the side to move at each recorded position. `resign` is never played.
- Phase timing: `phase_times.py` wraps the encode and forward (inference), `rules.step` and refill (engine stepping), replay append (writing), and training with `torch.cuda.synchronize()` at phase boundaries when CUDA is used, so the per-iteration log shows where time goes.

The Node reference game (`playGame(masterSeed, iteration, gameIndex, net, cfg)` in `selfplay/game.ts`) keeps its previous behavior: one `Mulberry32` per game seeded `deriveSeed(masterSeed, iteration, gameIndex)`, `sampleRlMove` with the same temperature schedule, `applyAction` for rules, and `scoreArea` at `maxTurns`.

**Training step.** For a batch of 256 records drawn from the replay ring with `np.random.Generator(PCG64(deriveSeed(seed, iteration, step)))`: expand planes on the device, forward, then

```
logits = policy logits (361) + pass logit, masked: occupied points and, when the flag is clear, pass
logp   = log_softmax(logits / temperature)[action]
v      = value head, z = reward
loss   = mean( -(z - v.detach()) * logp ) + c_v * mean((v - z)^2) - c_e * entropy      # original formula
```

The policy term above is the original formula. It is unbounded below and caused the entropy collapse of the first full run. Section 10 (Requirement 23) replaces it by a normalized, floored term, and it keeps the original formula as the special case `normalizeAdvantages = false`, `logpFloor = -inf`.

Defaults (after section 10): Adam, learning rate 3e-4, weight decay 1e-4, `c_v = 1.0`, `c_e = 0.01` (the first diagnostic used 0.02), gradient clip 5.0, `trainSteps = ceil(newSamples * replayRatio / batch)` with `replayRatio = 1`, replay window 20000 samples (about two iterations of 128 games). `fp32` by default. When `amp: true`, autocast covers only the network forward pass, and the loss and the exported weights stay fp32 (Requirement 6.22).

**Budget, checkpoints and logging.**

- The budget is checked between steps (a finished `GameBatch`, a Node chunk, or one training step; games in flight inside a `GameBatch` are not checkpointed, so a stop mid-batch finishes that batch first). When used, the trainer writes a final checkpoint, exports the artifact of the latest network, and exits 0 (Requirement 6.21). `iterations` also bounds the run, whichever comes first.
- A checkpoint is a directory `checkpoints/rl-bot/ckpt-000012/` with `state.pt` (model, optimizer, torch and numpy generator states), `replay.bin`, `meta.json` (format `rl-ckpt-v1`, code version, config, iteration, phase, `batchesDone` or `chunksDone`, `selfPlayBackend`, `nextGameIndex`, `trainStep`, `elapsedSeconds`, replay offsets, file SHA-256 values) and a `DONE` marker written last. It is built in `ckpt-000012.tmp/` and renamed, then `LATEST` is replaced atomically with `os.replace`. Only the last two complete checkpoints are kept. Checkpoints are written at each iteration end and every `checkpointMinutes` (default 10) at the next step boundary.
- Resume reads `LATEST`, verifies `DONE`, format version and every SHA-256, and continues from the recorded phase. A problem exits non-zero with a message and writes nothing (Requirement 6.26). The new run's budget counts from its own start; `elapsedSeconds` accumulates for the log and the manifest (6.25).
- Startup prints the self-play games per iteration, `maxTurns`, and estimated seconds per iteration from a timed sample (one short `GameBatch` of 20 plies and five training steps) (6.14, 6.24). With `compareBackends: true` it also times the same number of plies on the node-reference backend and prints the speed ratio (6.29). Per-iteration JSON lines record games, mean length, win share by color, loss terms, `phaseTimes` (`inferenceSeconds`, `engineSeconds`, `replaySeconds`, `trainSeconds`, `checkpointSeconds`, `exportSeconds`), `positionsPerSecond`, `batchOccupancy`, `inferenceFraction`, and `torch.cuda.max_memory_allocated()` (6.10, 6.23, 6.28). A startup estimate of memory (training activations `batch * channels * points * 4 bytes * saved tensors`, plus the `GameBatch` tensors and inference activations `gameBatchWidth * channels * points * 4 bytes * 2`, plus network and optimizer state) rejects configs above `gpuMemoryLimitGB = 5` and names `gameBatchWidth` when the batch is the cause (6.31).
- Conformance gate: `train.py` calls `conformance.run_golden_check()` before the first game. It loads `fixtures/golden/*.json`, verifies that the recorded TS Engine version, `enc-v1` version and `PACKED_LAYOUT` match the Python side, and replays a fast subset (all targeted cases and 200 golden games) through `pyengine` on the selected device. Any difference exits non-zero with the check name and the first diverging case (6.30). The `node-reference` backend skips the gate.
- Determinism: in CPU mode `torch.use_deterministic_algorithms(True)` with `cpuThreads` fixed (default 1 for tests). GPU runs are best effort. The final artifact depends only on seed, config, dependency versions and iteration count (6.8, 6.16).

Pinned dependencies live in `requirements.txt` (torch built for CUDA 12.1 wheels, which support the GTX 1660's compute capability 7.5, numpy, pytest, hypothesis). Exact versions are chosen and checked on the target machine when the tooling is implemented. Node dependencies are pinned in the repository `package-lock.json` (6.9, 7.22).

### 5. Evolution tooling (Evo Bot)

**Config** (all validated; an invalid field exits non-zero naming it, Requirement 7.21):

| Field | Default | Rule |
| --- | --- | --- |
| `seed` | 1 | uint32 |
| `featureCount` | 32 | integer 20..50 |
| `populationSize` | 64 | even, at least 4 |
| `generations` | 1000 | positive; the budget normally stops the run first |
| `budgetSeconds` | 14400 | positive |
| `tournamentRounds` | 4 | each individual plays this many games against population members |
| `anchorGames` | 2 | games per individual against Bob, colors alternating |
| `maxTurns` | 250 | games longer than this are scored with `scoreArea` |
| `eliteCount` | 4 | less than `populationSize` |
| `selectionTournamentSize` | 3 | parent selection |
| `crossoverRate` | 0.9 | else the child copies parent A |
| `mutationRate` | 0.15 | per gene |
| `mutationSigma` | 0.1 | Gaussian step; decays by `sigmaDecay` (default 0.98) per generation |
| `maxCandidates` | 80 | candidate cap, written to the manifest |
| `workers` | CPU count minus 1 | |
| `checkpointDir` | `tools/training/checkpoints/evo-bot` | |

**Fitness schedule** (`schedule.ts`): `buildSchedule(config, generation)` returns an ordered list of game specs `{ index, blackId, whiteId | 'bob', seed }`. Tournament round `r`: shuffle individual indices with a generator seeded by `deriveSeed(seed, generation, r)` and pair neighbors; the first of each pair plays Black. Then `anchorGames` games per individual against Bob with alternating colors. `seed = deriveSeed(seed, generation, index)`. The schedule is a pure function, so the fitness values do not depend on the worker count (Requirement 7.9). Fitness is the mean game score over the individual's games (win 1, draw 0.5, loss 0).

**Game** (`fitness.ts`): `playEvoGame` uses `chooseEvoMove` for Evo sides and `bobBestAction` for the anchor, with a `Mulberry32` per side derived from the game seed. It stops at two passes or `maxTurns` (scored with `scoreArea`). Evolution and the browser use the same `chooseEvoMove`, including the candidate cap.

**Operators** (`operators.ts`, all pure and taking a `Mulberry32`):

```ts
export function tournamentSelect(fitness: number[], k: number, rng): number;       // ties: lower index
export function uniformCrossover(a: Float32Array, b: Float32Array, rng): Float32Array; // each gene copied from a or b
export function gaussianMutate(w: Float32Array, rate: number, sigma: number, rng): Float32Array; // Math.fround, same length
export function nextGeneration(pop: Individual[], cfg, generation, seed): Float32Array[];
```

`nextGeneration` copies the `eliteCount` highest-fitness individuals unchanged (ties by lower index), then fills the rest with `tournamentSelect` twice, crossover with probability `crossoverRate`, then mutation. Its generator is `Mulberry32(deriveSeed(seed, generation, BREED))`. Gaussian samples use Box-Muller on the generator.

**Initial population.** Individual 0 is a prior in the style of Bob (`own_count +1`, `enemy_count -0.8`, all else 0). The rest are the prior plus `N(0, 0.3)`, so early generations are not pure noise given a 4-hour budget.

**Loop** (`evolve.ts`): for generation `g` from the resume point: evaluate fitness for `population[g]`, log, write the checkpoint (population with fitness, best, `generation = g`, `elapsedSeconds`, config, seed, format `evo-ckpt-v1`, code version), then stop if `g + 1 === generations` or the budget is used, else breed `population[g + 1]`. Resume reads the checkpoint of the last completed generation and breeds from its stored fitness. Generators are derived per use, so the checkpoint's "generator state" is the master seed plus the generation counter, and resume equals an uninterrupted run (7.15). Checkpoints are JSON with Float32 weights written as numbers (a Float32 widened to double round-trips exactly through `JSON.stringify` and `JSON.parse`), plus a `DONE` marker holding a SHA-256 of the JSON. Writes go to `ckpt-N.tmp/` then rename, and `LATEST` is replaced atomically.

**Export.** The best individual of the last evaluated generation is written with `exportArtifact` (manifest `kind: heuristic-weights`, `featureSetVersion: feat-v1/L`, `search: { radius: 2, maxCandidates }`, `progress: { unit: 'generation', count: cumulative, trainingSeconds: cumulative }`).

**Timed sample.** At startup it plays two sample games, prints the games per generation and estimated seconds per generation (Requirement 7.19). A rough estimate on 16 logical processors: 256 games per generation at about 10 s each over 15 workers is near 3 minutes, so on the order of 80 generations in 4 hours. The real numbers come from the sample.

### 6. Evaluation (Arena), latency, labeling

**Agents** (`arena/agents.ts`): a registry `AgentSpec -> (state, seed) => Action` covering `uct-mcts@<ms>` (`searchBestAction`), `do-better-bob`, `proliferator`, `rl-bot` and `evo-bot` (artifacts read with `fsSource` through the shared loader, so the Arena exercises the real load checks). Agent code is imported from `packages/client/src/ai/*`, which has only Engine dependencies.

**Matchups** (Requirements 15.1 to 15.4): each learned player against UCT MCTS at 3000 ms (50 games), Bob (100), Proliferator (100), plus RL Bot against Evo Bot (100). Game `i` has the learned player as Black when `i` is even. The game seed is `deriveSeed(seed, matchupId, i)`. Games run in a `worker_threads` pool. Before the first game, the Arena plays two timed sample games per matchup and prints the estimated wall-clock time (15.6).

**Statistics** (`stats.ts`): successes `s = wins + 0.5 * draws`, `winRate = s / n`, and a 95% Wilson interval on `(s, n)`. With 50 games and rate 0.5 the half-width is about 13 points, matching the "about plus or minus 14" in the requirements.

**Bars** (`bars.ts`): the table from the requirements as a constant, `{ opponent: { min, target } }` per player.

**Latency benchmark** (`latency.ts`): a committed fixture of serialized games (`fixtures/latency-positions.json`) gives 30 positions: early (turn about 2), middle (about 60) and late (about 150 to 250), produced by playing Bob against Proliferator with fixed seeds. For each learned player, with the model loaded, it times `learnedAction`-equivalent calls (`chooseRlMove` or `chooseEvoMove`) 20 times per position after a warm-up, and reports median and 95th percentile. It reads `LATENCY_BUDGET_MS` (100) unless `--latency-budget` is passed (at most 300), and flags "over budget" when p95 exceeds it (14.5 to 14.8). The Reference_Machine record comes from `os.cpus()[0].model`, `os.cpus().length`, `process.version`, `os.platform()` and `os.release()`.

**Report** (`report.ts`): `reports/<player>.json` and a rendered `reports/<player>.md`. Contents: player, `modelSha256`, manifest progress, Reference_Machine, latency (median, p95, budget, over-budget flag), and for each matchup the games, wins, losses, draws, win rate, interval, minimum bar, target bar, whether each is met, the UCT budget used, and wall-clock seconds (15.5, 15.7, 15.10, 15.12, 16.1). The report lists the missed matchups when any minimum bar is missed (16.3). Reports are committed with the artifact.

**Finalize** (`finalize.ts`): `experimentalFromReport(report, manifest)` returns `false` only when `report.modelSha256 === manifest.sha256`, every matchup against UCT MCTS, Bob and Proliferator meets its minimum bar, and the latency is within the budget. Otherwise `true`, including when no report exists (Requirements 16.2, 16.3, 16.7). `finalize` rewrites the manifest's `experimental` field and nothing else. It is a separate step because the Arena needs the artifact before the flag can be decided.

### 7. Build, ignore rules and workspace wiring

- Root `package.json` workspaces gain `packages/learned` and `tools/training`. `packages/client/package.json` gains `"@go-life/learned": "*"`, an internal workspace dependency bundled by Vite and not a new external runtime dependency (Requirement 9.6). `tools/training/package.json` pins `tsx` to the version already installed (4.23.16) and `@types/node`.
- Artifacts live in `packages/client/public/models/<player-id>/{manifest.json,weights.bin}`. Vite copies `public/` to `dist/` unchanged.
- `.gitignore` gains `tools/training/checkpoints/`, `tools/training/runs/`, `tools/training/.venv/`, `__pycache__/`, `*.pyc` (Requirement 16 and the approved checkpoint decision). Reports and fixtures are committed.
- `packages/learned` gets `build` and `typecheck` scripts like the engine package, so the root `npm run build` and `typecheck` cover it. `tools/training` has `typecheck` and `test` scripts. Python tests run with `pytest` from `tools/training/rl`.
- The Training_Directory is outside `packages/client`, so Vite never sees it (Requirement 9.15, 9.16). A client test builds with Vite into a temp directory and checks that the output holds the model files and nothing from `checkpoints/`.
- Python tooling adds no client dependency. Golden vectors live in `tools/training/fixtures/golden/` and are committed. CI runs `npm run golden:check -w tools/training` (regenerate into a temp directory and compare bytes with the committed files, which fails when the TypeScript Engine or encoder changed without regeneration) and then `pytest` for the Python suite including the larger differential run.

### 8. Python engine port, golden vectors and conformance

#### 8.1 `pyengine` rules

`GameBatch` tensors are described in section 4. The port reproduces `applyAction` from `turn.ts` step by step. For a batch of games and one action per game:

1. **Gate.** Games with `status != playing` reject with `game-over`. `resign` sets `status = ended`, the other side wins, and no other tensor changes (the self-play never plays it, but conformance covers it). A placement outside `0..N-1` rejects with `out-of-bounds`, an occupied point with `occupied`.
2. **Place.** Write the stone to a copy of the board. **Step 2 capture:** for each of the four orthogonal neighbors of the placed point that hold an enemy stone, remove that enemy group if it has no liberty (`captureAdjacentEnemies`). **Suicide:** after the capture, if the placed stone's group has no liberty, reject with `suicide`.
3. **Life and capture (`lifeAndCapture`).** If `turn >= lifeActivationTurn`, replace the board with one Life generation (team-specific counting over the 8 Moore neighbors, as in `life.ts`: an empty point becomes black or white when exactly 3 neighbors have that color and the other color does not also have exactly 3; a stone survives when it has 2 or 3 friendly neighbors and at most 3 neighbors in total, otherwise it is removed; boundary points have fewer neighbors). Then `captureZeroLiberty` for the opponent of the mover, and then for the mover, in that order, on the board as changed by the previous removal.
4. **Superko.** For a placement, the resulting position key (board plus next player) is checked against the game's history table. A hit rejects with `repetition`. Passes skip the check but still add their key. The key is `(zobrist_lo, zobrist_hi)` of the board and the player to move, computed incrementally from a per-point random table seeded by a fixed constant (not by the training seed), so keys are stable.
5. **Commit.** Update the board, history table, `to_move`, `turn`, `passes` (a placement resets it, a pass increments it). When `passes >= 2`, run `score.py` and set the status and result.

**Batched group computations (`groups.py`).** Given a board `[B,N]` and a color, group labels start as the point index for stones and propagate the minimum label across the four neighbors with a masked `min` over a padded `[B,21,21]` view, repeated until no label changes in any game of the batch (a worst-case snake needs up to about 180 iterations on 19x19, a typical position needs 10 to 25). Group liberties come from a scatter of empty-neighbor flags into labels (`index_add` over labels), so "group has a liberty" is `liberty_count[label] > 0`. Capture removes all points whose label has zero liberties among the targeted groups. The number of propagation iterations is the main cost driver and is logged in `engineSeconds` detail. An optional optimization (not required for conformance) uses a doubling label-jump to cut iterations.

**Legal masks (`legal.py`).**

- `legal_mask_full(batch) -> [B,N] bool` computes, for every empty point, the same accept or reject as `applyAction` by evaluating the candidate move for all points in chunks (default 32 points per chunk, to bound memory). It is used by conformance tests and for the `legalMoves` equivalence.
- `is_legal_lazy(batch, points) -> [B] bool` evaluates only one point per game (the sampled one). It shares the code of `rules.step` in a dry-run mode and is what self-play uses (section 4).

**Scoring (`score.py`).** Area scoring from `score.ts`: stones plus empty regions bordered by only one color, plus komi for White. Empty regions are labeled with the same label-propagation routine as groups, and a region's bordering colors are reduced with a scatter `max` over labels. Territory assignment and the winner follow `scoreArea`, including a draw when the totals are equal.

**Device handling.** All state tensors are created on the selected device. Rules use `uint8`, `int16`, `int32`, `int64` and `bool` only. Hashes use `int64` tensors with XOR (stored as signed `int64`, compared for equality). Nothing in `pyengine` uses `float` except `encode.py`, which produces `float32` planes of 0, 1 and scalar values computed from integers by exact operations (division by 2 and 100 and `clamp`), so the planes are bit-equal to the `Float32Array` that `expandPacked` returns.

**`reference.py`.** A deliberately slow, line-by-line single-game port of `turn.ts`, `go.ts`, `life.ts` and `score.ts` in plain Python. It is not used in training. It exists so that a bug found in the tensor code can be separated from a misreading of the TypeScript rules (the golden corpus decides which one is right), and the differential test compares the tensor engine, the reference port and the TypeScript Engine pairwise.

#### 8.2 Golden vector generation (`src/golden/generate.ts`)

Command: `npm run golden -w tools/training` writes `tools/training/fixtures/golden/`. Command `npm run golden:check` regenerates into a temp directory and compares bytes with the committed files. The generator uses only the TypeScript Engine and `@go-life/learned` (never Python), and is deterministic (fixed seeds, canonical JSON, sorted keys).

Files:

| File | Content |
| --- | --- |
| `meta.json` | `engineVersion` (hash of `packages/engine/src/*.ts` file contents), `encodingVersion` (`enc-v1`), `packedLayout`, `generatorVersion`, `seed`, board sizes, counts, `defaultConfig` (a copy of the Engine `DEFAULT_CONFIG`, currently `lifeActivationTurn` 15, so Python and the tests never hard-code the default) |
| `cases.json` | Targeted cases. Each case: `name`, `config` (`size`, `komi`, `lifeActivationTurn`, `repetitionRule`), `board` (digit string), `toMove`, `turnNumber`, `consecutivePasses`, `positionKeys` (the keys of earlier positions as `board+toMove` strings so superko can be tested), `actions` (an ordered list), and for each action the expected `result` (`ok` plus `reason`, or `board`, `toMove`, `turnNumber`, `consecutivePasses`, `status`, `result`, and the `trace` fields `removedByGo`, `died`, `born`, `removedByGoAfterLife`), and `legalMoves` before each action. |
| `games.json` | Complete games. Each game: `config`, `seed`, `policy` (`random-legal`, `random-with-passes`, `bob-mixed`), `actions`, and per ply `board`, `toMove`, `turnNumber`, `consecutivePasses`, `status`, `legalMoves`, and the final `result` and scores. At least 60 games per size, about 150 plies each (long enough to cross the life activation turn and trigger superko rejections), plus 10 games per size that stop at `maxTurns`. |
| `encoder.json` | For about 120 positions drawn from `games.json` and `cases.json`: `size`, `board`, `toMove`, `turnNumber`, `lifeActivationTurn`, `consecutivePasses`, the `packed` position (`bits` as hex, `scalars`) and the expanded tensor as a hex string of the `Float32` little-endian bytes. |
| `artifact.json` | A tiny fixed network (1 block, 8 channels), its weights as hex, the Float32 outputs of `buildPolicyValueModel` for 3 positions, and the SHA-256 and byte length of the artifact that `exportArtifact` writes. |

Targeted case builders (`cases.ts`) cover: single-stone and multi-stone captures, a capture by the last liberty, suicide of a single stone and of a group, a placement that is a legal capture although it has no liberty before the capture, superko rejection of a repeated position, a repeated position that is allowed because the mover differs, capture and Life interaction (a stone that would be captured only after Life changes the neighbors, and Life births next to a stone that then has zero liberties), Life births and deaths in corners and on edges, the life activation boundary (turn `lifeActivationTurn - 1`, `lifeActivationTurn`, `lifeActivationTurn + 1`), one pass, two passes ending the game, a pass after a placement, resign, a rejected action after the game ended, out-of-bounds and occupied points, and a full-board position with scoring of neutral regions, for sizes 9, 13 and 19 where relevant.

The `engineVersion` is a hash over the engine source files, so a changed rule without regeneration fails `golden:check` and the conformance suite (Requirement 19.9).

#### 8.3 Conformance tests

`tools/training/rl/tests/test_conformance.py`:

- **Golden engine tests.** For each case and each game in the golden files, replay actions through `pyengine` (batched: all golden games of one size run as one `GameBatch`, so the batched code is what is tested) and compare after every ply the board, `to_move`, `turn`, `passes`, `status`, `result`, accept or reject with reason, and `legal_mask_full` against the expected `legalMoves`.
- **Golden encoder tests.** Compare `pyengine.encode` output to `encoder.json` with `torch.equal` on the byte level (viewing floats as `int32`), and the packed bit planes and scalars. They also check `meta.json` versions against the Python constants.
- **Golden artifact test.** Python exports the fixture network and compares bytes and SHA-256 with the TypeScript export, then runs a float64 PyTorch forward and compares with the TypeScript outputs within 1e-5.
- **Differential test.** `golden/diff-server.ts` is a Node process that reads JSON lines (`{ size, config, actions }`) and prints, for every prefix, the TypeScript Engine state and legal move list. The pytest generates `D` seeded random games per size (default 20 in the standard run, 500 in CI), where moves are drawn from the TypeScript legal moves (so rejection paths are covered by also proposing 5% random occupied, suicidal and superko points), sends the sequences to the server, and compares each ply with `pyengine` and with `reference.py`. On a difference it prints the seed, board size, ply index, the action, and a board diff. This is the only test that starts Node from Python, and it is skipped with a clear message when Node is missing.
- **Device parity.** The same golden run on the CUDA device (when available) gives exactly equal tensors to the CPU run.

CI runs the golden checks and a 500-game-per-size differential on the CPU. The CUDA run is local only, as CI machines usually have no GPU, and is a documented manual step in the README.

#### 8.4 Rollout order

The port is built in this order, each step gated by golden tests: (1) the generator and golden files, (2) `reference.py` passing them, (3) tensor `board`, `groups`, `life`, `rules` passing them, (4) `score`, (5) `legal_mask_full`, (6) `encode`, (7) `batched_selfplay` and the timed sample, (8) trainer integration with the startup gate.

### 9. Seeded openings (Requirement 22)

Purpose: give the network structured positions to learn from while it is still too weak to produce them (see the measured finding in "Interpretations and caveats"). The change touches only RL self-play data. Evo Bot, the Evolution_Trainer, the Arena, the artifact format and the browser are unchanged.

```
tools/training/
  src/openings/
    generate.ts      Opening_Generator: seeded games on the TS Engine, writes the library
    format.ts        OpeningLibrary types, canonical serialize, strict parse, validate
    choose.ts        chooseOpening(seed, iteration, gameIndex, share, count)
    cli.ts           npm run openings -w tools/training -- --seed ... --per-side 2000
  rl/
    openings.py      Opening_Loader: load, verify, replay through pyengine, cache states
    config.py        gains the `openings` section and open_share_at(cfg, iteration)
  fixtures/golden/openings.json   small seeded library, replayed states, legal sets, choices
  runs/openings/library-19.json   generated default library (git-ignored)
```

**Generator (`generate.ts`).** The library has `2 * perSide` slots (default `perSide = 2000`). Slot `k` targets Black to move when `k` is even and White to move when `k` is odd, so both sides are equally represented. For slot `k` and attempt `a` (starting at 0):

1. `gameSeed = deriveSeed(librarySeed, k, a)`. A `Mulberry32(deriveSeed(gameSeed, 1))` draws the plies and the agent mix.
2. The agents are chosen per game: Proliferator versus Proliferator, or, with probability `bobMixShare` (default 0), Bob versus Proliferator with the colors assigned by a draw. Each agent plays through the same functions as the in-game dispatch (`handleAIRequest` path in `ai/search.ts`) with a per-move seed `deriveSeed(gameSeed, ply)`.
3. The activation turn `A` is read from `DEFAULT_CONFIG.lifeActivationTurn` at generation time and written to the header (never a literal). With probability `postActivationShare` (default 0.5) the ply is drawn uniformly from `[max(minPly, A + 1), maxPly]`, otherwise from `[minPly, min(maxPly, A)]`. An empty interval falls back to the other one. Only plies whose side to move equals the slot target are eligible (the Engine alternates sides on every accepted action, so this is a parity rule, and the generator checks the Engine state instead of assuming it).
4. The game is played on `newGame(DEFAULT_CONFIG with size 19)` up to the drawn ply. If the game is no longer `playing` before that ply (two passes or `maxTurns`), the attempt is discarded and `a` is incremented (Requirement 22.8). A limit of 50 attempts per slot raises an error that names the slot.
5. The stored position is the list of accepted actions (a point index `y * size + x`, or `-1` for a pass), the side to move, the ply, the agent mix and `gameSeed`. `resign` is never played.

Generation is a pure function of `(librarySeed, config, engineVersion, agentVersion)`. It runs in a `worker_threads` pool over slot ranges and the results are written in slot order, so the file does not depend on the worker count (the same rule as the other tools).

**Format (`format.ts`).** Canonical JSON with sorted keys, like the golden files.

```ts
interface OpeningLibrary {
  header: {
    format: 'glopen-v1';
    generatorVersion: number;
    engineVersion: string;            // same hash as fixtures/golden/meta.json
    agentVersion: string;             // informational: hash of bob.ts and proliferator.ts
    librarySeed: number;
    boardSize: number;                // 19
    gameConfig: GameConfig;           // copy of DEFAULT_CONFIG with size, incl. lifeActivationTurn
    plyRange: [number, number];       // [20, 120]
    postActivationShare: number;
    bobMixShare: number;
    perSide: number;                  // 2000
    counts: { black: number; white: number; total: number };
    bodySha256: string;               // SHA-256 of the canonical JSON of `positions`
  };
  positions: Array<{
    toMove: 'black' | 'white';
    ply: number;                      // equals moves.length
    agents: 'proliferator-proliferator' | 'bob-proliferator';
    gameSeed: number;
    moves: number[];
  }>;
}
```

`parseLibrary` rejects an unknown `format`, wrong field types, `ply !== moves.length`, counts that disagree with `positions`, and a `bodySha256` mismatch. The default file is about 1 MB.

**Loader (`openings.py`).** `load_library(path, golden_meta, cfg)`:

1. Reads and verifies the file: format, `bodySha256`, counts, and `engineVersion == golden_meta.engineVersion`. Any failure exits non-zero with a message that names the file and the problem. A stale `engineVersion` also prints the command that regenerates the library (`npm run openings -w tools/training`) (Requirements 22.10, 22.11).
2. Selects the positions whose `ply` is inside the configured `plyRange`, in file order, so a library can be generated with a wider range than a run uses. An empty selection is a config error that names `openings.plyRange`.
3. Replays all selected move lists through `pyengine` in `GameBatch` chunks of 256: at step `t` every position with `t < ply` receives its action and the others are masked inactive. Any rejected action exits non-zero naming the file, the position index and the ply (Requirement 22.13). The result is cached on the host as `OpeningStates`: `board [K,N]`, `to_move [K]`, `turn [K]`, `passes [K]`, `status [K]`, `n_hist [K]` and `hash_table [K, maxPly + 1, 2]` (about 20 MB for 4000 positions). The replay uses the same `rules.step` as self-play, so it also rebuilds the superko hash history exactly (Requirement 22.12).
4. Verifies at load that the `turn` of every cached state equals its `ply`, `status` is `playing` and `to_move` equals the recorded side.

`run_golden_check()` additionally replays `fixtures/golden/openings.json` and compares every cached tensor, the legal mask and the hash history against the TypeScript values, so a drifting engine port is caught before the first game (Requirement 22.14). Because rules are integer logic, the check is identical on CPU and CUDA.

**Choice function.** `chooseOpening(seed, iteration, gameIndex, share, count)` exists in TypeScript (`choose.ts`) and Python with the same arithmetic: `rng = Mulberry32(deriveSeed(seed, iteration, gameIndex, OPENING_TAG))`, with `OPENING_TAG = 0x4f50454e` exported from `@go-life/learned` `constants.ts`. `u1 = rng.next()`: when `u1 >= share` the game starts from the empty board. Otherwise `u2 = rng.next()` and the index is `floor(u2 * count)`. The golden `openings.json` stores expected choices for a grid of inputs, so both implementations are tied together. Sampling streams of the moves are separate (`deriveSeed(seed, iteration, gameIndex)`), so the opening draws never consume them and `share = 0` changes nothing (Requirement 22.19, 22.20, 22.25). The function reads no Game_Batch state, so a game's choice does not depend on the other games of the batch.

**Schedule (`config.py`).** `open_share_at(cfg, i)`:

- `linear`: `max(openingShareFloor, openingShare * (1 - i / decayIterations))`.
- `step`: `openingShare` for `i < stepIteration`, otherwise `openingShareFloor`.

`i` is the absolute iteration counter, so a resumed run continues the same schedule (Requirement 22.30). The result is clipped to `[0, 1]`. Validation (Requirement 22.17): `openingShare` and `openingShareFloor` in `[0, 1]`, `openingShareFloor <= openingShare`, `decayIterations >= 1`, `stepIteration >= 0`, `plyRange[0] >= 1`, `plyRange[0] <= plyRange[1]`, `plyRange[1] < maxTurns`, `shortGamePlies >= 1`, `schedule` one of `linear` or `step`, and a non-empty `libraryPath` when `enabled`. Default section in `config.default.json`:

```json
"openings": {
  "enabled": true,
  "libraryPath": "runs/openings/library-19.json",
  "openingShare": 0.5,
  "schedule": "linear",
  "openingShareFloor": 0.1,
  "decayIterations": 40,
  "stepIteration": 20,
  "plyRange": [20, 120],
  "shortGamePlies": 30
}
```

The library is read only when `enabled` is true and the share is above 0 in at least one iteration of the run (`open_share_at` over `0 .. iterations - 1`, or the whole run when the budget decides). Otherwise the trainer never touches the file (Requirement 22.25).

**Batched self-play changes (`batched_selfplay.py`).** A function `start_game(slot, gameIndex)` replaces the current "fresh game" step in both the initial fill and the `refill` mode:

1. Compute `chooseOpening(...)` with the share of the current iteration.
2. Empty board: reset the slot tensors as before.
3. Opening: copy the cached `OpeningStates` row into the slot (`board`, `to_move`, `turn`, `passes`, `status`, `n_hist`, and `hash_table[slot, :ply + 1]`, with the remaining rows zeroed), and set `net_plies[slot] = 0` and `opening_ply[slot] = ply`.

Per ply nothing else changes: encode, forward, mask, sample, step, record. Differences from the empty-board path are in the bookkeeping:

- A sample is recorded only for plies played in the loop, so the opening plies never enter the replay (Requirement 22.22).
- The temperature index is `net_plies[slot]` and not the Engine turn (Requirement 22.24). The pass rule uses `turn` (Engine turn) and `maxTurns` ends the game on the Engine turn, so an opening of 100 plies leaves 200 plies of the default 300.
- Rewards come from the final result, as before, and a game at `maxTurns` is scored with `scoreArea`.
- Games of one batch can mix openings and empty-board games, in `refill` and `drain` mode. A game's result depends on `(seed, iteration, gameIndex, weights, batch width, library sha256)` and not on its batch neighbors (Requirement 22.21, 22.27). Property 29 is extended with the library in the key.
- The `hash_table` width `T = maxTurns + 1` already holds the opening history because `plyRange[1] < maxTurns`.

**Node reference changes (`selfplay/game.ts`, `selfplay/cli.ts`).** `playGame` takes an optional `openings` provider `{ states, share }`. The CLI gets `--openings <path>`, `--opening-share <x>` and `--iteration <i>`; Python computes the share and passes it, so the schedule exists once. For an opening, `playGame` replays the move list with `applyAction` from `newGame` and then plays as before with the temperature index counted in network plies. With `--opening-share 0` or no `--openings` the code path is the existing one (Requirement 22.26). The two backends are tied by the golden `openings.json` choices and by Property 35.

**Logging and warnings (`train.py`).** Each per-iteration JSON line gains `openingShare`, `openingGames`, `meanGameLength` (Engine turn at game end, so it includes opening plies), `meanNetworkPlies`, `shortGamePlies` and `shortGameFraction` (games with fewer total plies than `shortGamePlies`). When `shortGameFraction >= 0.5` a warning line states the fraction and the share (Requirement 22.31, 22.32). These fields are also computed with openings disabled, so the degenerate empty-board case is visible in logs that do not use openings.

**Checkpoints.** `meta.json` gains `openings: { enabled, librarySha256, config }`. Resume compares the recorded `librarySha256` with the file on disk and exits with both paths and hashes on a mismatch, writing nothing (Requirement 22.28, 22.29). A checkpoint written before this change has no `openings` field and is treated as `enabled: false`. Resuming it with a positive share is therefore a mismatch and exits with a message that says so, which avoids mixing data from two regimes in one resumed run.

**README.** `tools/training/README.md` gains a "Seeded openings" section: the generate command, the default values, how to disable them (`openings.enabled: false` or `openingShare: 0`), the rationale and the measured numbers (about 17 plies untrained from the empty board, about 241 plies and 40 stones for Proliferator versus Proliferator) (Requirement 22.34).

### 10. Bounded policy loss (Requirement 23)

**Measured problem.** In the 4-hour run (100 iterations, 72 minutes), `policyLoss` went from -0.4 to between -100 and -435 and the entropy fell to about 0.1. The Arena result was 0 of 50 against UCT MCTS, 35% against Bob, 30% against Proliferator and 0 of 100 against Evo Bot. A 10-minute diagnostic with `replayWindow` 20000, `openingShare` 0.9 (floor 0.5) and `entropyWeight` 0.02 kept games at 130 to 180 plies, and the entropy still fell from 2.3 to 0.5 in 4 iterations with `policyLoss` reaching -24. So the collapse is caused by the unbounded term `-(z - v.detach()) * logp`, and not only by replay staleness. White wins 86% to 100% of the self-play games and the value loss stays at about 0.3 to 0.6, so advantages are large and signed by color.

**Why it diverges.** For a record with advantage `a < 0`, the term is `|a| * logp`, which decreases without limit as `logp -> -inf`. Gradient descent keeps pushing the probability of already unlikely losing moves toward zero. The softmax then moves mass onto a few moves and the entropy falls. The entropy bonus (`c_e = 0.01`) has a gradient that is small against advantages of size 1 and more, so it cannot hold the policy.

**Design decisions.**

| Decision | Choice | Rationale |
| --- | --- | --- |
| Advantage scale | Per-batch normalization over the Valid_Policy_Records, behind `training.normalizeAdvantages` (default true). | Removes the color bias in the mean (a batch dominated by White wins has a mean advantage far from 0 for both colors) and fixes the scale at 1, so `learningRate` has the same meaning across iterations. |
| Bound | Log-probability floor `training.logpFloor` (default `log(1e-3)`). For `a < 0` the term uses `max(logp, floor)`. | A move that is already below 0.1% stops being pushed down. The term is bounded and has zero gradient there. |
| Positive advantages | Unchanged: `-a * logp >= 0`. | The term is bounded below by 0 and a likely good move cannot lower the loss without bound. |
| Alternatives not chosen | Larger entropy weight alone; KL penalty to the previous policy; PPO clipped ratio. | The first only delays the collapse (diagnostic run). The second needs the previous policy (a second forward pass and stored logits). The third needs old log-probabilities in the replay record and several epochs per batch, which changes the replay record format. |

**Loss, written for implementation.** Let `V` be the Valid_Policy_Records of the batch, `n = |V|` (at least 1 for the division), `adv_i = z_i - v_i.detach()`.

```
mu, sigma = mean(adv_V), std_population(adv_V)          # logged as advMean, advStd (before normalization)
a_i  = (adv_i - mu) / (sigma + 1e-8)  if normalizeAdvantages else adv_i
lp_i = logp_i
cut_i = (a_i < 0) and (lp_i < logpFloor)                 # Floor_Cut_Record
term_i = -a_i * lp_i               if a_i >= 0
term_i = -a_i * max(lp_i, logpFloor)   if a_i < 0        # torch.clamp(lp_i, min=logpFloor): zero gradient where lp_i < logpFloor
policy_loss = sum_V(term_i) / n
policyCutFraction = sum_V(cut_i) / n
loss = policy_loss + c_v * value_loss - c_e * entropy_mean       # value and entropy terms unchanged
```

**The bound.** For `a_i >= 0`, `term_i = a_i * |lp_i| >= 0` because `lp_i <= 0`. For `a_i < 0`, `term_i = |a_i| * max(lp_i, F) >= |a_i| * F = -|a_i| * |F|`, where `F = logpFloor <= 0`. Therefore `policy_loss >= -max_V |a_i| * |F|`. With normalized advantages, `|a_i| <= sqrt(n - 1)` for `n` records (a property of the population standard deviation), so the worst case with `F = log(1e-3)` and `n = 256` is about -110. This worst case needs one record with an extreme advantage and all negative records at the floor, so it is loose. The practical bound is the per-batch one, `max|a_i| * 6.9`, and normalized advantages of a two-outcome game are mostly within 1 to 3, which gives about -7 to -21. The previous values of -100 to -435 came from raw advantages with no floor, and the per-batch bound is what the acceptance check compares against. With `F = -inf` the bound does not hold, and the term is the original one (Requirement 23.7).

**Details.**
- `torch.clamp(logp, min=F)` passes zero gradient for `logp < F` and gradient 1 at `logp == F` and above. The cut test uses strict `<`, so a record exactly on the floor counts as not cut. The tests build records away from the equality.
- `a_i < 0` is decided after normalization, so the floor acts on the sign of the normalized advantage. With normalization off it acts on the raw `z - v`.
- The statistics `advMean` and `advStd` are those of step 1 of the formula (before normalization) and are computed whether or not normalization is on, so the log shows how large and how biased the raw advantages are. They are floats in `terms`, like the existing `policyLoss`.
- A batch with fewer than 2 Valid_Policy_Records has `sigma = 0`, so `a_i = 0` and the policy term is 0. This is not an error.
- Valid-record masking, the pass flag, `temperature` and the entropy term are unchanged.

**Configuration** (`config.py`, `config.default.json`, `training` section; validation in the existing style with dotted names):

| Field | Type and range | Default |
| --- | --- | --- |
| `training.normalizeAdvantages` | boolean | true |
| `training.logpFloor` | number at most 0, or `-Infinity` | `log(0.001)` (-6.907755...), written as a literal number in JSON |
| `training.entropyWarn` | number at least 0 | 0.5 |

Changed defaults: `training.replayRatio` 1 (was 2), `training.learningRate` 3e-4 (was 1e-3), `training.replayWindow` 20000 (was 200000, about two iterations of samples at 128 games of about 80 recorded plies; it must stay at least `training.batchSize`), `openings.openingShare` 0.9 (was 0.5), `openings.openingShareFloor` 0.5 (was 0.1), `openings.decayIterations` 200 (was 40), `iterations` 1000 (was 100, so that `trainingBudgetSeconds` is the stopping rule). The Python literal `-Infinity` is accepted by `json.load`, and `_num` is extended with a flag that allows it for `logpFloor` only. A value of NaN or a positive number names `training.logpFloor`.

**Logging** (`train.py`, `finish_iteration`). The per-iteration JSON line gains `advMean`, `advStd` (mean over the training steps of the iteration of the batch statistics, before normalization), `policyCutFraction` (mean over the steps) and keeps `entropy` and `policyLoss`. `policyLoss` is also reported as its minimum over the steps, `policyLossMin`, together with `policyBound` (the largest `max|a_i| * |F|` over the steps), so the bound is visible and `policyLossMin >= -policyBound` can be read from one line. When the iteration `entropy` is below `training.entropyWarn`, a warning line states the entropy, the threshold and the iteration, in the same style as the short-game warning. The warning is a pure function of the entropy and the threshold, `entropy_warning(entropy, threshold, iteration)`, which returns `None` or the line.

**Resume and checkpoints.** `check_resume_config` already compares every flattened config field except the set `RESUME_MAY_DIFFER` and the `openings.` prefix, so `training.normalizeAdvantages` and `training.logpFloor` are compared as soon as they exist in the config, and a checkpoint written without them fails with `config field 'training.logpFloor' is -6.9..., but the checkpoint was written with None`. This message names the field and both values, and nothing is written (Requirement 23.13). The same applies to `training.learningRate`, `training.replayRatio` and the other already compared fields. `training.entropyWarn` is added to `RESUME_MAY_DIFFER` because it only controls a log line (Requirement 23.14). `-inf` compares equal to `-inf` in Python, so a run with the floor off resumes with the floor off. The old `rl-bot` checkpoint therefore cannot be resumed under the new defaults, and the README tells the user to start a fresh run with a new checkpoint directory.

**Acceptance check.** A manual 10-minute CUDA diagnostic with the new defaults, run as `python -m tools.training.rl.train --config <file with trainingBudgetSeconds 600> --checkpoint-dir <new dir> --run-dir <new dir>` (the flags of `parse_args`; the budget has no flag of its own). Pass criteria: the mean entropy of the iteration 5 line is at least 1.0, and no `policyLoss` of the first 5 iterations is below the bound of Requirement 23.6, for which the trainer also logs `policyBound` (`max|a_i| * |F|` of the worst batch step of the iteration). The numbers are written into the README. This is a measurement and not a CI test, and it does not guarantee that training reaches the strength bars.

**README.** `tools/training/README.md` gains a "Bounded policy loss" section under "Train RL Bot": the change, the measured numbers above, the meaning of `advMean`, `advStd`, `policyCutFraction`, `entropy` and the entropy warning, the new defaults, and the statement that the previous `rl-bot` checkpoint cannot be resumed (use a new `--checkpoint-dir`).

### 11. Lookahead RL Bot: afterstate value player (Requirements 24 to 29)

**Background (measured).** The policy-gradient RL Bot did not work. The old loss collapsed (4 h, 100 iterations: `policyLoss` to -435, entropy about 0.1, Arena 0/50 against UCT MCTS, 35% against Bob, 30% against Proliferator, 0/100 against Evo Bot; this is the shipped, experimental `rl-bot` model). The bounded loss of section 10 was stable but did not learn (4 h, 159 iterations, about 20,000 games: entropy stayed at 5.25 to 5.5, close to uniform over about 300 points; quick Arena 11% against Bob, 6% against Proliferator, 0/20 against Evo Bot; not shipped). White wins 86% to 99% of the self-play games, so one result per game says little about one move. Evo Bot, a one-ply lookahead with about 32 weights, beats Bob 96%, Proliferator 97% and UCT MCTS 24%. The lesson used here is that one-ply lookahead through the Engine is a strong base, so RL Bot keeps it and learns only the evaluation.

**Why an afterstate value helps.**
- *The comparison cancels bias.* All candidates of one position are scored by the same network on positions that differ by one move. A constant offset in the value caused by color or komi (White wins most games) is added to every candidate and does not change the ranking. The policy network instead had to produce absolute move preferences from a color-signed signal.
- *The Engine does the rules.* Captures, suicide, superko and the Life generation are inside `applyAction`. The network never has to learn what a capture or a Life death does. It judges the resulting board.
- *Terminal results are exact.* A candidate that ends the game gets WIN_SCORE, LOSS_SCORE or DRAW_SCORE from the Engine, as in Evo Bot.
- *Denser, local credit.* Each ply trains on the value of the position that was chosen, with TD(lambda) targets that bootstrap from later values, so the target is not only the one noisy result of the game.

**Move choice (TypeScript, `packages/learned/src/players/lookaheadMove.ts`).**

```
lookaheadMove(state, model, manifest, rng):
  cands = evoCandidates(state.board, manifest.search.radius, manifest.search.maxCandidates)   // reused, exported from evoMove.ts
  if passAllowed(state, manifest.policy.passMinTurn) or cands is empty: cands.push(PASS)
  for c in cands:
    r = applyAction(state, c)                  // Engine, includes Life
    if r rejected: skip
    if r.status == finished: score = WIN/LOSS/DRAW from the mover's viewpoint (terminalScore, as Evo Bot)
    else: pending.push(r.state)
  values = model.forwardBatch(expand(encodePacked(s)) for s in pending)   // one call, in [-1, 1]
  score(c) = -values[i]                         // Value_Perspective
  non-finite scores are dropped; none left -> fallback 'non-finite'
  return selectBest(scores, cands, always legal, rng)    // same tie-break as Evo Bot
```

`evoCandidates` is the existing Evo Bot generator: empty points within Chebyshev `radius` of any stone, ranked by occupied Moore neighbors and then distance to the center, capped at `maxCandidates`, with the empty board giving the point nearest the center. The pass rule is the one of the RL Bot (`passMinTurn`, or no placement is legal), not Evo Bot's always-evaluated pass, so the manifest carries both `search` (`radius`, `maxCandidates`) and `policy.passMinTurn`. The same `selectBest` is used as in Evo Bot, so terminal ranking and tie-breaks are shared code. Every candidate was accepted by `applyAction` already, so the final guard of the dispatch only protects against code errors.

**Value perspective (single convention).** The afterstate `s'` is the Engine state after the move, so the player to move in `s'` is the opponent of the mover (the Engine also applies the Life generation if the move triggers it). `s'` is encoded by the unchanged `enc-v1` function, which encodes "own" and "enemy" relative to the player to move. The network output `v(s') in [-1, 1]` (tanh) is the expected result for the player to move in `s'`. The candidate score is `-v(s')`. Python and TypeScript both use `encodePacked`/`pyengine.encode` on the Engine's returned state and negate in the same place. The manifest field `valuePerspective` is `"to-move-negated"`, so a future change of the convention cannot load by accident. Golden vectors fix the packed bits and the expanded tensor of afterstates and the value of a fixture network.

**Network.** Reuses the stem, residual block and value head layer kinds of the policy-value network (`packages/learned/src/net`), with the policy head removed. Default: stem 9 to 16 channels, 2 residual blocks of 16 channels, value head with global pooling and a hidden layer of 32 (at most `MAX_VALUE_HIDDEN`), tanh output. Limits stay at 4 blocks and 32 channels. Cost estimate: stem about 1.3k multiply-adds per point, a block with two 3x3 convs of 16 channels about 4.6k each, so about 10.5k per point and 3.8M per 19x19 position, against about 27.5M for 4 blocks of 32 channels (which measures about 20 ms in TypeScript). The expected cost is therefore about 3 ms per forward pass, and 32 candidates cost about 100 ms plus 32 `applyAction` calls. The estimate is close to the 100 ms target. The latency benchmark decides, and the levers in order are: fewer candidates (24, 16), 12 channels, then a recorded budget of up to 300 ms (Requirement 14 criterion 8). A batched `forwardBatch` shares the weight setup and the buffers across the candidates, and an implementation task measures whether it is faster than a loop (the outputs must be equal either way).

**Artifact and loader.** New `ModelKind` value `"afterstate-value"` with a new `AfterstateValueManifest`: the common fields of `ManifestBase`, `encodingVersion` (`enc-v1`), `layers`, `search: { radius, maxCandidates }`, `policy: { passMinTurn }`, `valuePerspective`. Size cap `SIZE_CAP_BYTES['rl-bot']` (1 MB) is unchanged. `LoadExpectation` for `rl-bot` lists the accepted kinds (`policy-value`, `afterstate-value`), `evo-bot` only `heuristic-weights`, and the loader returns a `LoadedModel` variant per kind. `modelRegistry` stores the loaded model with its kind, and `learnedAction` chooses `rlMove` or `lookaheadMove` by kind. The policy-value path is untouched, so the shipped model works until it is replaced. `modelInfo` reads `experimental` and `supportedSizes` from either kind. The Arena agent factory, the latency benchmark and `finalize` look the kind up from the manifest. A validation of `search.radius` (1 to 4), `search.maxCandidates` (1 to 128), the architecture limits and `valuePerspective` rejects bad manifests with the usual load failure reasons.

**Python side (`tools/training/rl`).**

| Module | Content |
| --- | --- |
| `afterstate.py` | `AfterstateValueNet` (the same layers as the TypeScript network, BatchNorm folded at export like the policy net), `candidate_sets(batch, radius, K)` (a tensor port of `evoCandidates`, same order), `afterstates(batch, cands)` (B x K applications by the Python_Engine, a legality mask, terminal flags and terminal results), `encode_afterstates`. |
| `lookahead.py` | Batched self-play: per ply, one `afterstates` call, one forward pass over the B x K afterstates (illegal and terminal slots are masked out of the forward pass by compaction), scoring, softmax selection, recording of chosen afterstate encodings, TD(lambda) target computation at game end, openings, per-game RNG streams. |
| `lookahead_train.py` or a `trainer: "lookahead"` branch of `train.py` | Iteration loop, replay of (encoding, target) records, MSE steps, logging, checkpointing, export. Shares config loading, the conformance gate, the budget, OOM handling and exit codes with `train.py`. |
| `warmstart.py` | Optional Warm_Start (below). |
| `bench_lookahead.py` | The throughput benchmark of Requirement 27. |
| `export.py` | Writes the `afterstate-value` artifact; bytes equal those of the TypeScript exporter. |

The candidate generator is a tensor port, so its order is part of the golden vectors (`candidates` cases in the afterstate golden file). Candidate ranking (occupied neighbors, then distance to center, with the index as the last tiebreak, as in the TypeScript code) is computed on the batch with a stable sort.

**Self-play and exploration.** Defaults: `gameBatchWidth` 64, training candidate cap K = 16 (play uses 32; a smaller K makes games cheaper and the value is learned on the candidates that rank highest by the shared proxy, which is also where the play-time choice is made), search radius 2. Each ply, the chooser of section 11 is run on the batch, except that the pick is sampled instead of taken greedily:

- a winning terminal candidate is always played (ties by the per-game stream);
- a drawing terminal candidate gets score 0, a losing terminal candidate is excluded unless every candidate loses;
- among the others, the probability is `softmax(score / tau)`, with `tau` falling linearly from 0.5 to 0.1 over `temperatureDecayIterations` (default 100).

Why softmax and not epsilon-greedy: the values live in [-1, 1] and good moves often differ by 0.05 to 0.2. A temperature of 0.5 to 0.1 explores moves that the network rates close to the best and rarely plays moves it rates much worse. Epsilon-greedy would play a uniformly random candidate with probability epsilon, and in a Go position most candidates are clearly worse, so the game is dominated by blunders and the targets get noisy. The cost is one more hyperparameter (the schedule), and the mean chosen value and the game length in the log show whether it fits.

**Targets (TD(lambda), lambda 0.8, discount 1).** Let `a_t` be the chosen afterstate at ply `t` of a game with `T` network plies, `u_t = -v(a_t)` the value for the mover at `t` (stored at play time), and `z_t` the game result from the viewpoint of the mover at `t` (+1, 0, -1; `scoreArea` at `maxTurns`). The target for the value of `a_t` from the perspective of the player to move in `a_t` (the opponent) is `-G_t`, where the lambda-return of the mover is computed backwards:

```
G_T = z_T
G_t = (1 - lambda) * (-u_{t+1}) + lambda * (-G_{t+1})        for t < T
target(a_t) = -G_t        // value for the player to move in a_t
```

The minus signs convert the next ply's viewpoint (the opponent) back to the mover at `t`. With `lambda = 1` the target is the plain outcome, with `lambda = 0` it is the negated next chosen value (one-step TD). Opening plies are not recorded, as in section 9, so the first recorded ply of a game that starts from an opening has no predecessor and the chain starts at its own ply. Targets are clipped to [-1, 1]. Why lambda 0.8: Monte Carlo targets carry the full noise of one result per game, which the measured runs showed to be too little information, and one-step targets bootstrap from an untrained network and propagate the result slowly through a 150-ply game. With lambda 0.8 the weight of a result 10 plies away is 0.8^10 = 0.11, so the credit reaches about the last 10 to 20 plies, while earlier plies learn mostly from bootstrapped values. If the targets look unstable in the acceptance run, `lambda` is a config field and 1.0 gives Monte Carlo.

Because only the chosen afterstates are trained, the value is learned on positions that the player actually reaches, and the comparison between candidates that were not played is learned only through later visits. The softmax exploration is what puts near-best candidates into the data. The design accepts this limitation, and the Warm_Start and the acceptance run are the checks.

**Loss and optimizer.** MSE between the network output (tanh) and the target, Adam, `training.learningRate` 3e-4, batch size 256, `training.replayWindow` 60000 afterstates (about 1.5 iterations of 128 games of about 150 plies, because TD targets computed from older values go stale), `training.replayRatio` 1. Iteration: 128 games (`lookahead.gamesPerIteration`, two Game_Batches of 64). No policy head, entropy term or advantage exists in this mode.

**Config.** New section `lookahead` in `config.default.json`: `searchRadius` 2, `maxCandidates` 16 (training), `playMaxCandidates` 32 (written to the manifest), `temperatureStart` 0.5, `temperatureEnd` 0.1, `temperatureDecayIterations` 100, `lambda` 0.8, `gamesPerIteration` 128, `valueHidden` 32, `blocks` 2, `channels` 16, and `warmStart: { method: "off", steps: 0, games: 200 }`. `config.py` validates each with a dotted name. A top-level `trainer` field ("lookahead" or "policy") selects the mode. `check_resume_config` adds `trainer` and the data-changing `lookahead` fields, and a checkpoint without `trainer` counts as "policy", so resuming an old run with the default config fails with a named field instead of mixing modes. The old `training.normalizeAdvantages`, `logpFloor` and `entropyWarn` fields are ignored by the lookahead mode and kept for the policy mode.

**Logging.** The per-iteration JSON line adds `valueLoss`, `meanChosenValue`, `candidateCount`, `meanGameLength`, `shortGameFraction`, `whiteWinShare`, `positionsPerSecond` and `phaseTimes` with `engine` (candidate generation, `applyAction`, encoding) and `inference` (forward pass) separately, next to the existing opening share fields and the short-game warning. The log style (one JSON line per iteration, warnings as separate lines) is unchanged.

**Throughput risk and the early measurement.** The Python_Engine now applies up to K candidates per game per ply, which multiplies the Engine work by K compared with one move per ply. The Afterstate_Batch has B x K entries, each needs placement, capture label propagation, a superko hash check, a Life generation and an encoding. The forward pass of the small network is cheap by comparison (3.8M multiply-adds per position, about 1.5 GFLOP for B = 64 and K = 16, a few milliseconds on a GTX 1660). The expected bottleneck is the Engine work, and the batch memory is B x K boards (for B = 128 and K = 48 about 6,000 boards, which fits in VRAM). Task 26.2 builds the afterstate generation and the bench, and task 26.3 runs it for B in {32, 64, 128} and K in {16, 32, 48}. The Throughput_Gate is `games per 4 h >= 2000` at the default width and training K, where `games per 4 h = plies per second x 14400 / meanGameLength` with an assumed length of 150 plies (the number is also printed for 241 plies, the Proliferator measurement). Decision on a failed gate: reduce K for training first (play keeps its K), then B, pick the largest grid cell that reaches 2000, change the defaults, and report to the user before the trainer is built (task 26.4 is a checkpoint with this report). Training with a smaller K than play is allowed because K is not part of the network.

**Warm start (optional).** `lookahead.warmStart.method`:

- `off` (default): the network starts from the initializer. Cheapest, no dependency on Evo Bot artifacts, and the seeded openings already avoid the empty-board collapse. The risk is that the first iterations play near-random games with an uninformative value.
- `evo-outcomes`: Node plays `games` (default 200) seeded Evo-versus-Evo games with the shipped Evo artifact on the TypeScript Engine and the trainer fits the value net to the TD(lambda) targets of the chosen afterstates for `steps` steps. This gives targets that come from real play.
- `evo-eval`: the net is fit to `tanh(score / s)` where `score` is Evo Bot's linear evaluation of the afterstate and `s` is a scale set from the data (the standard deviation of the scores). This is cheap, needs no outcomes, and the network learns to imitate a known-good evaluation, but it can only reach Evo Bot's quality and the scale is arbitrary.

Trade-off: any warm start costs Node game time and pulls the early play toward Evo Bot's style, which may limit exploration of other plans, in exchange for a useful starting point. The warm start data come from Node generation under `deriveSeed`, are fit once, and the completion is recorded in the Training_Checkpoint (`warmStart: { done, steps, loss }`). The default is off, and the acceptance run is the place to try `evo-outcomes` with a small number of steps.

**Compatibility and non-changes.** The policy trainer, `rlMove`, the policy-value loader path, Evo Bot, the Engine, the Arena strength bars and the artifact checks of Requirement 9 for the other kinds are unchanged. Requirement 9 criteria 2 and 9 apply with the kind sets of Requirement 25.

**Files touched (summary).** `packages/learned`: `artifact/manifest.ts`, `artifact/loader.ts`, `artifact/exporter.ts`, new `net/afterstateNet.ts`, new `players/lookaheadMove.ts`, export of `evoCandidates`, `constants.ts` (limits). `packages/client/src/ai`: `learned/learnedAction.ts`, `learned/modelRegistry.ts`, `learned/modelInfo.ts`. `tools/training`: Arena agent factory, latency benchmark, finalize, golden generator (afterstate cases), README. `tools/training/rl`: the modules above, `config.py`, `config.default.json`, `train.py` dispatch, `checkpoint.py`, `export.py`.

## Data Models

```ts
export const MANIFEST_FORMAT_VERSION = 1;
export type ModelKind = 'policy-value' | 'heuristic-weights';

interface ManifestBase {
  formatVersion: 1;
  player: LearnedPlayerId;
  supportedSizes: number[];             // [19]
  weightsFile: string;                  // "weights.bin"
  weightBytes: number;
  sha256: string;                       // lowercase hex of the weight file
  sizeCapBytes: number;                 // 1_048_576 or 16_384, recorded for the report
  seed: number;                         // uint32 training seed
  trainedAt: string;                    // ISO 8601
  progress: { unit: 'iteration' | 'generation'; count: number; trainingSeconds: number };
  experimental: boolean;
}

export interface PolicyValueManifest extends ManifestBase {
  kind: 'policy-value'; player: 'rl-bot';
  encodingVersion: 'enc-v1';
  layers: LayerSpec[];
  policy: { passMinTurn: number };
}

export interface HeuristicManifest extends ManifestBase {
  kind: 'heuristic-weights'; player: 'evo-bot';
  featureSetVersion: string;            // "feat-v1/32"
  weightCount: number;                  // equals L
  search: { radius: number; maxCandidates: number };
}

export type ModelManifest = PolicyValueManifest | HeuristicManifest;

export type LayerSpec =
  | { kind: 'stem'; kernel: 3; in: number; out: number }
  | { kind: 'res-block'; kernel: 3; channels: number }
  | { kind: 'policy-head'; kernel: 1; in: number }
  | { kind: 'value-head'; in: number; hidden: number };
```

**Weight file layout.** Little-endian Float32, tensors in this order, each flattened in the stated index order. `tensorSpecs(layer)`:

| Layer | Tensors |
| --- | --- |
| `stem` | `W[3][3][in][out]`, `b[out]` |
| `res-block` | `W1[3][3][c][c]`, `b1[c]`, `W2[3][3][c][c]`, `b2[c]` |
| `policy-head` | `Wp[in]`, `bp[1]`, `Wpass[in]`, `bpass[1]` |
| `value-head` | `Wv1[2*in][hidden]`, `bv1[hidden]`, `Wv2[hidden]`, `bv2[1]` |

For Evo Bot the file is just `Float32[weightCount]`.

**Architecture validation (`validateArchitecture`).** Exactly one `stem` first, then `res-block`s, then one `policy-head`, then one `value-head`. `stem.in === 9`; every `res-block.channels`, `policy-head.in`, `value-head.in` equals `stem.out`; `0 <= blocks <= 4`; every channel count `<= 32`; `hidden <= 64`. Total weight count times 4 plus the manifest size must not exceed 1 MB.

**Canonical manifest JSON.** `serializeManifest` writes keys in a fixed order with two-space indentation and a trailing newline, so equal manifests give equal text. `parseManifest` rejects unknown `formatVersion` and kind, wrong field types, non-finite numbers, a `sha256` that is not 64 lowercase hex characters, and `supportedSizes` entries other than 9, 13 or 19.

**Training checkpoint metadata (`meta.json` for RL, `checkpoint.json` for Evo).**

```ts
interface CheckpointMeta {
  format: 'rl-ckpt-v1' | 'evo-ckpt-v1';
  codeVersion: number;               // bumped on any change to encoding, features or training math
  encodingVersion?: string; featureSetVersion?: string;
  config: unknown; seed: number;
  iteration?: number; phase?: 'selfplay' | 'train'; chunksDone?: number; trainStep?: number; // RL
  generation?: number;                                                                       // Evo
  elapsedSeconds: number;
  files: Record<string, string>;     // file name -> SHA-256
}
```

**Evaluation report** (`reports/<player>.json`):

```ts
interface EvaluationReport {
  player: LearnedPlayerId; modelSha256: string; createdAt: string; seed: number;
  referenceMachine: { cpu: string; logicalCores: number; node: string; os: string };
  latency: { medianMs: number; p95Ms: number; budgetMs: number; overBudget: boolean };
  matchups: Array<{
    opponent: 'uct-mcts' | 'do-better-bob' | 'proliferator' | 'rl-bot' | 'evo-bot';
    uctBudgetMs?: number; games: number; wins: number; losses: number; draws: number;
    winRate: number; ci95: [number, number];
    minBar?: number; targetBar?: number; meetsMin?: boolean; meetsTarget?: boolean;
    wallSeconds: number;
  }>;
  experimental: boolean;
}
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

Reflection on the prework: criteria 1.5, 1.6 and 5.3 are one statement about `resolvePlayer`. Criteria 4.1, 4.2 and 4.4 are one save/load round trip. Criteria 8.5, 8.6, 9.3 and 9.7 to 9.10 are one "any single defect is rejected" statement. Criteria 10.1 to 10.3, 10.6 and 11.3 are one "fallback equals Bob" statement. Criteria 12.1 to 12.3 and 12.5 are one legality statement per player. Criteria 6.4, 6.11, 7.12 and 15.11 are one reward statement. Criteria 16.1 to 16.3, 16.7, 14.7 and 14.8 are one labeling statement. Criteria 18.1 to 18.5, 19.1 to 19.3, 19.7, 19.11 and 19.12 are one engine equivalence statement (Property 27), and criteria 8.3, 21.1, 21.2, 21.4 and 21.7 are one encoder equivalence statement (Property 28). Timing, hardware, throughput, GPU memory, UI-layout and build-output criteria are not properties and appear as examples or integration tests in the Testing Strategy.

### Property 1: Player identifier resolution

*For any* value, `resolvePlayer` returns the value unchanged when it is one of `'uct-mcts'`, `'do-better-bob'`, `'proliferator'`, `'rl-bot'` or `'evo-bot'`, and returns `'uct-mcts'` for every other value (other strings, `undefined`, numbers, objects).

**Validates: Requirements 1.5, 1.6, 5.3, 17.3**

### Property 2: Saved game opponent round trip

*For any* reachable game state, any `humanTeam` and any opponent value, saving through `LocalStore` and loading returns the same state and team, and returns `opponent` equal to the value when it is a valid `PlayerId` and equal to `'uct-mcts'` otherwise.

**Validates: Requirements 4.1, 4.2, 4.4**

### Property 3: Computer labels

*For any* `PlayerId` and any model info (absent, `experimental: true`, or `experimental: false`), `playerLabel(id)` starts with the player's display name, and contains the text "experimental" if and only if the player is a Learned_Player and its info has `experimental: true`.

**Validates: Requirements 1.3, 16.5, 17.12**

### Property 4: Notice and setup note content

*For any* Learned_Player, fallback reason and board size, `fallbackNotice` contains the player's display name and "Do Better Bob", and for reason `unsupported-size` also contains the board size. *For any* player id and board size, `setupNote` is non-null if and only if the player is a Learned_Player and the size is not in its supported sizes, and then contains the player's display name and the phrase "uses Do Better Bob moves on this board".

**Validates: Requirements 10.4, 11.4, 11.5**

### Property 5: SHA-256 matches the reference implementation

*For any* byte array (including empty and lengths around the 55, 56, 63, 64 and 65 byte block boundaries), `sha256Hex` equals the digest of `node:crypto`.

**Validates: Requirements 9.7**

### Property 6: Manifest round trip

*For any* valid `ModelManifest` of either kind, `parseManifest(serializeManifest(m))` succeeds and equals `m`, and `serializeManifest` of two equal manifests gives equal text.

**Validates: Requirements 8.4, 9.2, 9.13**

### Property 7: Export then load round trip

*For any* valid network (random architecture within the limits, random weights, random board position of size 9, 13 or 19) and *for any* valid Weight_Vector of length 20 to 50, exporting an artifact and loading it with `loadArtifact` succeeds, and the loaded model returns outputs equal within 1e-5 to those of the original model on the same input: logits, pass logit and value for the network, and the score of a feature vector for the Heuristic_Evaluator.

**Validates: Requirements 9.11, 9.14**

### Property 8: Any single artifact defect is rejected

*For any* valid artifact and *for any* single defect drawn from {wrong SHA-256, wrong `weightBytes`, truncated or padded weight file, unsupported `formatVersion`, wrong `kind`, wrong `player`, total size above the Size_Cap of the requesting player, wrong `encodingVersion`, wrong `featureSetVersion`, `weightCount` different from the feature count, unparsable manifest text}, `loadArtifact` returns `ok: false` with the reason that corresponds to the defect, and the unmodified artifact loads.

**Validates: Requirements 8.5, 8.6, 9.3, 9.7, 9.8, 9.9, 9.10, 10.2, 10.3, 17.6**

### Property 9: Registry attempts are bounded and failures are cached

*For any* sequence of `ensure` calls for any players with *any* pattern of fetch outcomes, the number of fetch attempts for a player never exceeds 2, integrity failures are never retried, and after a final failure every later `ensure` for that player returns the same cached failure without another fetch.

**Validates: Requirements 10.5**

### Property 10: Registry players are independent

*For any* interleaved sequence of `ensure` calls on both players, the status sequence observed for a player is the same as when only that player's calls are made with the same source outcomes.

**Validates: Requirements 10.7**

### Property 11: Fallback plays Bob's move

*For any* playing game state (sizes 9, 13 and 19), any seed, any Learned_Player and any failure condition (fetch failure, each integrity failure, unparsable manifest, unsupported board size, missing artifact), `handleAIRequest` returns the action that `bobBestAction(state, { rng: createRng(seed) })` returns, the response carries a `fallback` report with the matching reason, and `applyAction` accepts the action.

**Validates: Requirements 10.1, 10.2, 10.3, 10.6, 11.3, 16.6, 17.4**

### Property 12: Position encoding

*For any* reachable game state, `expandPacked(encodePacked(state))` is deterministic, has `9 * size * size` finite values in {0, 1} or the scalar ranges of the plane table, and equals an independent reference that builds each plane directly from the state. *For any* reachable state, swapping the stone colors and the side to move gives a state whose planes 0, 1, 7 and 8 are equal to the original's, and whose plane 3 is flipped.

**Validates: Requirements 8.1, 8.3, 17.7**

### Property 13: Feature vector

*For any* reachable playing state, any accepted action and any `L` from 20 to 50, `extractFeatures` writes `L` finite values, and the result for `L` is a prefix of the result for 50.

**Validates: Requirements 8.2, 17.11**

### Property 14: Masked best selection

*For any* score array that may contain NaN and infinities, any candidate set and any legality predicate, `selectBest` returns `null` when no candidate is both finite and legal; otherwise it returns a legal candidate whose score equals the maximum finite score among legal candidates, equals a brute-force computation, and for equal seeds returns the same candidate. When several legal candidates share the maximum, the result is one of them.

**Validates: Requirements 12.1, 12.4, 13.3**

### Property 15: RL Bot returns a legal action

*For any* reachable game state of size 19 and any seed, with a fixture network of random weights, `chooseRlMove` returns an action that is `pass` or a point in `legalMoves(state)` (never `resign`), `applyAction(state, action).ok` is true, a state with `status !== 'playing'` returns `pass`, and a deep snapshot of the state is unchanged after the call. When `turnNumber < passMinTurn` and at least one placement is legal, the action is a placement.

**Validates: Requirements 12.1, 12.2, 12.3, 12.5, 12.6, 17.1**

### Property 16: Evo Bot plays the best one-ply move

*For any* reachable game state, any Weight_Vector, any seed and a configuration with `maxCandidates` at least the number of empty points, `chooseEvoMove` returns an action whose evaluator score equals the maximum, over `legalMoves(state)` and pass, of an independent computation (`applyAction`, then `terminalScore` or the dot product of the features). *For any* configuration with a smaller cap, the action is `pass` or a member of `legalMoves(state)`, is accepted by `applyAction`, and the state is unchanged. A state with `status !== 'playing'` returns `pass`.

**Validates: Requirements 12.1, 12.2, 12.3, 12.5, 12.6, 17.11**

### Property 17: Deterministic inference

*For any* reachable game state, seed and loaded model of either kind, two calls to the move function return equal actions, and the call reads neither `Math.random` nor the clock.

**Validates: Requirements 13.1, 13.2, 17.2**

### Property 18: Architecture validation and size independence

*For any* `LayerSpec` list, `validateArchitecture` accepts it if and only if it has the form stem, 0 to 4 residual blocks, policy head, value head, with consistent channel counts, every channel count at most 32, and a total artifact size within 1 MB. *For any* accepted architecture and its weights, `forward` returns a finite logit array of length `size * size` for sizes 9, 13 and 19 with the same weights, and the weight count does not depend on the size.

**Validates: Requirements 6.19, 14.1, 14.2**

### Property 19: Node reference self-play samples and rewards

*For any* seed, game index and fixture network, the games produced by the Node reference `playGame` contain only actions that `applyAction` accepts when replayed from the start, record exactly one sample per ply, alternate the side to move, and assign each sample the reward +1, -1 or 0 that matches the game result from that side's viewpoint, where a game that reaches `maxTurns` takes its result from `scoreArea`. Playing the same game twice gives byte-equal samples. *For any* list of samples, `writeSamples` then `readSamples` returns an equal list.

**Validates: Requirements 6.3, 6.4, 6.11, 7.12, 12.7, 15.11**

### Property 20: Evolution operators

*For any* two parent vectors of equal length, `uniformCrossover` returns a vector of that length in which every gene equals the gene of one of the parents at the same position. *For any* vector, `gaussianMutate` returns a finite vector of the same length with Float32-representable values. *For any* population and fitness values, `nextGeneration` returns exactly `populationSize` vectors of the configured length, and its first `eliteCount` entries are exact copies of the highest-fitness individuals.

**Validates: Requirements 7.5, 7.6, 17.14, 17.15**

### Property 21: Population and fitness schedule

*For any* valid configuration and seed, the initial population has `populationSize` vectors of length `featureCount`, and `buildSchedule` is a pure function: calling it twice gives the same list, every individual appears in exactly `tournamentRounds` tournament games and `anchorGames` anchor games, anchor game colors alternate, and every game seed is `deriveSeed(seed, generation, index)`, so fitness does not depend on the worker count.

**Validates: Requirements 7.3, 7.4, 7.9**

### Property 22: Evolution is reproducible and resumable

*For any* seed, configuration and split generation `k`, running `evolve` with a pure synthetic fitness function for `G` generations produces the same final Weight_Vector, checksum and cumulative generation count as running `k` generations, writing a checkpoint, reading it, and running the remaining `G - k`. Running twice with the same seed gives the same result.

**Validates: Requirements 7.8, 7.10, 7.15, 16.9**

### Property 23: Evolution checkpoint round trip and corruption rejection

*For any* evolution state, writing a checkpoint and reading it returns an equal state. *For any* single-byte change or truncation of any checkpoint file, or a changed format version, the loader returns an error that names the problem, and no file in the checkpoint directory changes.

**Validates: Requirements 7.14, 7.18**

### Property 24: Arena statistics and color alternation

*For any* `wins`, `losses` and `draws` with at least one game, `winRate` is in [0, 1], the 95% interval `[lo, hi]` satisfies `0 <= lo <= winRate <= hi <= 1`, and multiplying all counts by an integer greater than 1 gives an interval that is no wider. *For any* game count `n`, the learned player has the Black side in games with an even index and the White side otherwise, so the two color counts differ by at most 1.

**Validates: Requirements 15.3, 15.5, 17.16**

### Property 25: Bars and experimental flag

*For any* matchup counts and bars, `meetsMin` is true if and only if `winRate >= minBar`, and `meetsTarget` is true if and only if `winRate >= targetBar`. *For any* evaluation report and manifest, `experimentalFromReport` is false if and only if the report's `modelSha256` equals the manifest checksum, every matchup against UCT MCTS, Bob and Proliferator meets its minimum bar, and the latency is not over budget; and it is true when no report exists.

**Validates: Requirements 14.7, 14.8, 16.1, 16.2, 16.3, 16.7, 17.16**

### Property 26: Worker replies are ordered and complete

*For any* sequence of requests whose handlers finish after random delays and may throw, the serial runner posts exactly one reply per request in request order, and a throwing handler yields a `pass` reply.

**Validates: Requirements 5.4**

### Property 27: Python engine equals TypeScript Engine

*For any* board size in {9, 13, 19}, any valid configuration (`lifeActivationTurn`, `komi`), any reachable position, and any action (a pass, a resign, an in-bounds point, or an out-of-bounds point, including actions that the Engine rejects), `pyengine` and the TypeScript Engine agree on whether the action is accepted and on the reject reason, and when it is accepted they give equal resulting boards, player to move, turn number, consecutive pass count, status and result (including scores for games ended by passes). *For any* reachable position, the boolean legal mask of `pyengine` equals the set that the TypeScript `legalMoves` returns, and applying the same random action sequence to both engines keeps them equal after every ply. The property is checked against the golden vectors and against a seeded differential run (the TypeScript Engine is the oracle).

**Validates: Requirements 18.1, 18.2, 18.4, 18.5, 19.1, 19.2, 19.3, 19.7, 19.11, 19.12**

### Property 28: Python encoder equals the shared encoder

*For any* reachable game state of any supported board size, the Python encoder output for that state equals the `@go-life/learned` `expandPacked(encodePacked(state))` tensor bit for bit, and the packed bit planes and scalars equal `encodePacked`. The property is checked against the encoder golden vectors and against states from the differential games. It holds on the CPU and on the CUDA device.

**Validates: Requirements 8.3, 21.1, 21.2, 21.4, 21.7**

### Property 29: Batched self-play is valid, independent of batch composition, and reproducible

*For any* seed, iteration, game index and fixture network, the samples of a game from `batched_selfplay` are the same whether the game runs alone or together with other games of the same `GameBatch` width configuration (with games padded by dummy games to keep the width fixed), replaying the recorded actions through the TypeScript Engine accepts every action, the recorded encoded position of every ply equals the shared encoder output for the replayed state, the Reward matches the game result from the viewpoint of the side to move (a game at `maxTurns` takes its result from the area score), and running twice with the same inputs in CPU mode gives equal samples. For the same recorded action sequence the node-reference and python-batched backends record equal encoded positions, flags and Rewards.

**Validates: Requirements 6.3, 6.4, 6.13, 12.7, 20.2, 20.3, 20.5, 20.8, 20.10**

### Property 30: Artifact bytes are language independent

*For any* valid fixture network and manifest fields, the Python exporter and the TypeScript `exportArtifact` write equal weight bytes, equal SHA-256 values and equal canonical manifest text, and the TypeScript loader loads the Python artifact and returns outputs equal within 1e-5 to the PyTorch float64 outputs.

**Validates: Requirements 9.11, 9.14, 21.5, 21.6**

Reflection for the seeded openings properties (Requirement 22): criteria 22.1 to 22.8 split into generator determinism (Property 31) and the validity of every stored position (also Property 31, one statement over generated libraries). Criteria 22.9 to 22.11 are one defect-table statement (Property 32). Criteria 22.12 to 22.15 are one replay equivalence statement (Property 33). Criteria 22.16 to 22.20 are one schedule and choice statement, split in two because they have different inputs (Properties 34 and 35). Criteria 22.21 to 22.27 are one self-play statement (Property 36). Checkpoint and resume (22.28 to 22.30), logging fields (22.31, 22.32), unchanged components (22.33) and the README (22.34) are example, smoke or regression tests in the Testing Strategy.

### Property 31: Opening libraries are deterministic and every stored opening is valid

*For any* library seed, any small generator configuration (board size 9 or 19, `perSide` from 1 to 6, a ply range, `postActivationShare`, `bobMixShare`), generating the library twice gives byte-identical files, and generating it with 1 and with 3 workers gives byte-identical files. *For every* stored position, replaying its `moves` from `newGame` with the header `gameConfig` through the TypeScript Engine accepts every action, ends with status `playing`, with `ply === moves.length`, the stored `toMove` equal to the Engine side to move, and `ply` inside the header `plyRange`. The header `gameConfig.lifeActivationTurn` equals `DEFAULT_CONFIG.lifeActivationTurn`, black and white counts equal `perSide`, and when the range contains plies above the activation turn and `postActivationShare` is 1, every stored ply is above it.

**Validates: Requirements 22.1, 22.2, 22.3, 22.4, 22.5, 22.6, 22.7, 22.8, 22.9**

### Property 32: Opening library round trip and defect rejection

*For any* valid library, `parseLibrary(serializeLibrary(lib))` equals `lib`, and serializing again gives the same bytes. *For any* single defect from the table (wrong `format`, wrong `bodySha256`, a changed move, `ply` different from `moves.length`, counts that disagree with `positions`, a stale `engineVersion` when checked against the golden `meta.json`, a truncated file, invalid JSON), loading is rejected with an error that names the file and the failing check, and for a stale `engineVersion` the error also names both versions.

**Validates: Requirements 22.9, 22.10, 22.11**

### Property 33: Python opening replay equals the TypeScript Engine

*For any* library generated by the TypeScript generator for a small configuration, and *for every* position in it, the `OpeningStates` row that the Python loader builds (board, player to move, turn number, consecutive pass count, status, superko hash history) equals the state that the TypeScript Engine reaches by replaying the same move list, the hash history contains exactly the Zobrist hashes of the TypeScript board keys of the positions along the replay, and the Python legal mask equals the set of the TypeScript `legalMoves`. Continuing the game from the cached state with the same random action sequence in both engines keeps them equal after every ply. The property is checked against the committed golden `openings.json` and against hypothesis-generated seeded libraries.

**Validates: Requirements 22.12, 22.13, 22.14, 22.15**

### Property 34: Opening share schedule and configuration validation

*For any* valid `openings` configuration and any iteration `i >= 0`, `open_share_at(cfg, i)` lies in `[openingShareFloor, openingShare]`, is non-increasing in `i`, equals `openingShare` at `i = 0` for the linear schedule, equals `openingShareFloor` for `i >= decayIterations` (linear) or `i >= stepIteration` (step), and equals the formulas of Requirement 22.18 elsewhere. *For any* configuration with exactly one invalid field from the list of Requirement 22.17, validation exits non-zero with a message that names that field.

**Validates: Requirements 22.16, 22.17, 22.18**

### Property 35: Opening choice is deterministic, batch independent and cross-language equal

*For any* seed, iteration, game index, `share` in `[0, 1]` and library size `count >= 1`, `chooseOpening` returns either no opening or an index in `[0, count)`, returns the same result when called again and when called in any order among other games, returns no opening for every game when `share = 0`, and returns an opening for every game when `share = 1`. The TypeScript and the Python implementations return equal results for the same inputs (checked on the golden grid and on generated inputs), and calling the function does not change the move sampling stream `deriveSeed(seed, iteration, gameIndex)` of any game.

**Validates: Requirements 22.19, 22.20, 22.25**

### Property 36: Self-play from openings records only network plies, is independent of batch composition, and equals baseline at share 0

*For any* seed, iteration, game index, fixture network and library, a game that starts from opening `k` with ply `p` records Training_Samples only for plies after `p`, the first recorded position equals the shared encoder output for the state after the opening, no recorded position belongs to a ply before `p`, the recorded actions replayed from the opening through the TypeScript Engine are all accepted, the Reward of each sample is the final result from the viewpoint of the side to move (a game at `maxTurns` takes its result from `scoreArea`, with the opening plies counted in the turn number), and the temperature of the `j`-th recorded sample is the schedule value at index `j`. The samples of a game are equal when it runs alone and when it runs with other games, in the same batch width, with mixed opening and empty-board games, in `refill` and in `drain` mode. Running twice with the same inputs in CPU mode gives equal samples. With `openingShare = 0` (or the section disabled) the samples are equal to those of a run that has no `openings` section, and the library file is not read. For the same opening and the same recorded action sequence, the node-reference and python-batched backends record equal encoded positions, flags and Rewards.

**Validates: Requirements 22.21, 22.22, 22.23, 22.24, 22.25, 22.26, 22.27**

### Property 37: Short-game statistics

*For any* non-empty list of game lengths and any `shortGamePlies >= 1`, `shortGameFraction` equals the number of lengths below `shortGamePlies` divided by the number of games, lies in `[0, 1]`, equals 0 when every length is at least `shortGamePlies`, equals 1 when every length is below it, and `meanGameLength` lies between the minimum and the maximum length. The warning of Requirement 22.32 is emitted if and only if the fraction is at least 0.5.

**Validates: Requirements 22.31, 22.32**

Reflection for the bounded policy loss properties (Requirement 23): criteria 23.2 and 23.3 are one normalization statement (Property 38). Criteria 23.4 to 23.6 split into the bound (Property 39) and the zero gradient of cut records (Property 40), which have different observables (a value and a gradient). Criteria 23.7 and 23.8 are one regression statement (Property 41). Criteria 23.1, 23.9, 23.10, 23.11, 23.12, 23.13, 23.14 and 23.15 are example, smoke or regression tests. Criterion 23.16 is a synthetic training test, because it is a statement about the outcome of an optimization and not about one function value. Criteria 23.17 and 23.18 are a manual measurement and a documentation task.

### Property 38: Advantage normalization has zero mean and unit spread

*For any* batch of Valid_Policy_Records with advantages `adv` of count `n >= 2` and population standard deviation above 1e-3, the normalized advantages have mean 0 within 1e-5 and population standard deviation 1 within 1e-4. *For any* batch whose advantages are all equal, or with a single valid record, the normalized advantages are all 0. Records that are not valid do not change the result: adding any number of invalid records leaves the normalized advantages of the valid records unchanged. With `normalizeAdvantages = false` the advantages used by the policy term equal `z - v` exactly.

**Validates: Requirements 23.2, 23.3**

### Property 39: The policy loss is bounded below

*For any* batch (random network outputs, rewards, actions, masks, temperatures, a finite `logpFloor` at most 0, and `normalizeAdvantages` true or false), the policy loss is at least `-max_i |a_i| * |logpFloor|` over the Valid_Policy_Records, where `a_i` is the advantage used by the term, and is finite. The batch generators include logits with magnitudes up to 50, so that `logp` falls far below the floor.

**Validates: Requirements 23.4, 23.6**

### Property 40: Floor-cut records contribute zero gradient

*For any* batch and any Floor_Cut_Record in it (negative advantage used by the term and `logp < logpFloor`), the gradient of the policy loss with respect to the logits of the batch row of that record is exactly 0. *For any* record that is not cut and has a nonzero advantage, the gradient with respect to its chosen logit has the sign of `-a_i` times the sign of `d logp / d logit`, so the move is pushed up for `a_i > 0` and down for `a_i < 0` while `logp >= logpFloor`. The logged `policyCutFraction` equals the number of cut records divided by the number of Valid_Policy_Records.

**Validates: Requirements 23.5, 23.11**

### Property 41: The loss equals the old formula when both options are off

*For any* batch, with `normalizeAdvantages = false` and `logpFloor = -inf`, the policy loss equals `mean(-(z - v.detach()) * logp)` over the Valid_Policy_Records of the old implementation (kept as a reference function in the test file), and the total loss, the value term and the entropy term equal those of the old implementation exactly (equal bits in float32 on the CPU).

**Validates: Requirements 23.7, 23.8**

### Property 42: Candidate sets are equal across languages and bounded

*For any* reachable state, search radius and cap, the Python Candidate_Set equals the TypeScript Candidate_Set element by element, contains at most the cap of placements, and every placement is an empty point within the radius of a stone (or the empty-board center point).

**Validates: Requirements 24.1, 26.4, 29.3**

### Property 43: The lookahead choice is legal and deterministic

*For any* reachable state, seed and valid afterstate-value model, the Lookahead_Chooser returns an action that `applyAction` accepts, the same action on every call with the same inputs, and leaves the input state unmodified.

**Validates: Requirements 24.3, 24.6, 24.10, 29.4**

### Property 44: Terminal candidates are ranked like Evo Bot

*For any* reachable state and network values, if a candidate wins the game the chosen action is a winning candidate, and if every candidate loses the chosen action is a losing candidate, and the chosen terminal candidate is the one that the shared `selectBest` picks for the same scores.

**Validates: Requirements 24.4, 24.6, 29.5**

### Property 45: A constant value network reduces the choice to the tie-break

*For any* reachable state, seed and constant network value, the chosen action equals the action that `selectBest` returns for the terminal scores and the equal non-terminal scores with the same seeded random source.

**Validates: Requirements 24.5, 24.6, 29.6**

### Property 46: Afterstate encoding and value are equal across languages

*For any* reachable state and candidate, the Python encoding of the afterstate equals the TypeScript `encodePacked` and `expandPacked` output bit for bit, and the Python network output on a fixture network equals the TypeScript output within 1e-5, and every output lies in [-1, 1].

**Validates: Requirements 24.5, 24.12, 29.1, 29.2**

### Property 47: TD(lambda) targets are bounded and interpolate between one-step and Monte Carlo

*For any* game with chosen values and an outcome in [-1, 1] and any lambda in [0, 1], every target lies in [-1, 1], the target for lambda 1 equals the outcome from the viewpoint of the player to move in the afterstate, and the target for lambda 0 equals the negated next chosen value (the outcome at the last ply).

**Validates: Requirements 26.9, 26.10, 26.20**

### Property 48: The afterstate-value artifact round trips, defects are rejected, and the old kind still loads

*For any* valid afterstate-value manifest and weights, serializing and parsing give an equal manifest and exporting then loading gives outputs within 1e-5, and *for any* single defect of the checks of Requirement 25 criterion 3 the loader rejects the artifact with the matching reason, and *for any* valid policy-value artifact of RL_Bot the loader still selects the policy chooser.

**Validates: Requirements 25.3, 25.5, 25.6, 25.8, 25.9, 29.7**

### Property 49: Lookahead self-play records are valid, independent of batch composition and reproducible

*For any* seed, configuration and small batch in CPU mode, every recorded afterstate is the Engine result of a legal chosen candidate, a game played alone equals the same game played inside a batch, and two runs with the same inputs record equal afterstates and targets.

**Validates: Requirements 26.3, 26.7, 26.8, 26.18**

## Error Handling

| Situation | Handling |
| --- | --- |
| Artifact fetch fails (network error, 404, HTML error page) | `fetch-failed`. One retry on a later request, then the failure is cached for the page session. The move is Bob's move with a fallback report. |
| Manifest is not JSON, has the wrong shape or an unknown field type | `parse-failed`, cached at once. |
| Format version, kind, owner, encoding version, feature set, weight length or architecture check fails | The matching reason, cached at once (deterministic, no retry). |
| Declared total size above the player's cap | `size-cap` before the weight file is downloaded. The cap comes from code, not the manifest. |
| Weight byte length or SHA-256 mismatch | `byte-length` or `checksum`, cached at once. |
| Board size not in `supportedSizes` | `unsupported-size`. The model stays loaded for 19x19 games. Bob's move, fallback report names the size. |
| All scores non-finite for every legal action | `non-finite`. Bob's move. |
| Model code throws, or the final `applyAction` guard rejects the chosen action | `internal-error`. Bob's move. If Bob cannot produce a move the outer `try/catch` returns `pass`. |
| Request arrives while the load is still running (sync path) | `not-loaded`. Only reachable if `handleAIRequest` is called without `ensure`. The worker always awaits `ensure`. |
| Load outlasts the controller timeout (`budget + 1500 ms`) | The existing controller fallback plays a random legal move for that turn. The load continues, and later requests use the model. |
| Game not `playing` | `pass`, no model needed. |
| Several identical fallback reports in one game | One notice per player, reason and size per game (a `Set` in each controller). |
| Manifest info cannot be fetched on the main thread | No experimental label, plain name, `[19]` assumed for the setup note. The worker still reports real failures. |
| Setup with a learned player on 9x9 or 13x13 | Setup note shown, game allowed, Bob's moves with one fallback notice. |
| Trainer config invalid | Exit non-zero with a message that names the field (RL: `config.py`, Evo: `config.ts`). |
| Network or weights exceed the architecture limits or the Size_Cap at export | Exit non-zero with a message naming the limit. No artifact is written. |
| Checkpoint missing `DONE`, wrong format version, hash mismatch, truncated or unparsable | Exit non-zero with a message that names the problem. The loader only reads, so existing files are unchanged. |
| Interrupted checkpoint write | The `.tmp` directory is ignored by the loader and deleted after the next successful write. `LATEST` always names a complete checkpoint. |
| Node reference subprocess fails or returns a short or corrupt sample file (node-reference backend only) | The RL trainer stops that iteration with a non-zero exit and keeps the last checkpoint. Sample headers are checked against the expected encoding version and record size. |
| Golden vectors missing, from another engine or encoder version, or a conformance check fails at startup | `train.py` exits non-zero before the first game, naming the check, the case and the first difference, and suggests `npm run golden` when the version differs. The `node-reference` backend skips the gate. |
| `pyengine` rejects an action that self-play sampled as legal, or accepts one the mask excluded | Resampling covers ordinary rejections (suicide, superko). A rejection of a masked-in point after the retry limit (default 8 rounds) falls back to pass for that game, and the count of such events is logged. A non-zero count in conformance tests fails them. |
| Label propagation does not converge within the iteration cap (default `N + 1`) | Raise an error that names the game index and board, and stop the iteration without writing a checkpoint. The cap is above the worst case, so this means a bug. |
| `GameBatch` memory estimate above the limit, or CUDA out-of-memory during self-play | Startup: exit naming `gameBatchWidth`. Runtime: catch the CUDA OOM once, halve `gameBatchWidth` for the rest of the run, log it, and continue. A second OOM exits non-zero keeping the last checkpoint. Halving changes the samples (the batch width is part of the determinism key), so the log records it. |
| Replay ring on the host exceeds the configured memory | Exit at startup naming `replayWindow`. |
| Python and Node disagree on the encoder in the sample-file path | The golden encoder check at startup covers it. The sample file header check (encoding version and layout) catches the rest. |
| CUDA device and CPU give different network floating-point results | Accepted, documented. Rules and encoder are integer and exact. Reproducibility is guaranteed in CPU mode only. |
| Training budget reached | Finish the current step, write the final checkpoint, export the artifact, exit 0 (experimental until an evaluation report says otherwise). |
| GPU not available | `train.py` uses CPU, prints a warning, and the run is expected to be much weaker. |
| GPU memory estimate above 5 GB | Exit non-zero naming the batch, `gameBatchWidth`, channel or replay setting. |
| Evaluation report missing or from a different model checksum | `experimentalFromReport` returns `true`. |
| Arena game exceeds `maxTurns` | Scored with `scoreArea` and counted normally. |
| Arena worker thread throws | The game is retried once with the same seed. A second failure aborts the run with the game spec in the message. |
| Opening library missing, unreadable, malformed, or `bodySha256` mismatch | `train.py` exits non-zero before the first game with a message that names the file and the problem. Only when the run uses openings (`enabled` and a positive share somewhere in the run). |
| Opening library `engineVersion` or format version differs from the golden `meta.json` | Refuse to start, exit non-zero, name the file, both versions and `npm run openings -w tools/training` as the regeneration command. |
| Python_Engine rejects an action while replaying an opening move list | Exit non-zero naming the file, the position index and the ply. This means a stale library that the version check missed, or an engine port bug. |
| No library position inside `openings.plyRange`, or invalid `openings` field | Exit non-zero naming the field (`openings.plyRange` or the invalid one). |
| Opening generator cannot find a game that lasts to the drawn ply within 50 attempts for a slot | Generator stops with an error naming the slot and the ply range, writes no file. |
| Generator output file already exists | Overwritten atomically (write to a temporary file, rename), so a failed run leaves the previous library unchanged. |
| Resume with a library whose SHA-256 differs from the checkpoint | Exit non-zero naming both files and hashes. Checkpoint files unchanged. A checkpoint without an `openings` record counts as `enabled: false`. |
| Degenerate data in an iteration (at least half of the games shorter than `shortGamePlies`) | A warning line with the fraction and the share. Training continues. |
| Invalid `training.normalizeAdvantages`, `training.logpFloor` (not a number, NaN, above 0) or `training.entropyWarn` (not a number, below 0) | Exit non-zero naming the field by its dotted name. |
| Resume of a checkpoint with a different `training.normalizeAdvantages` or `training.logpFloor`, or without these fields (written before the bounded loss) | Exit non-zero with `config field '<name>' is <current>, but the checkpoint was written with <recorded>`. Checkpoint files unchanged. The README says to start a new run in a new `--checkpoint-dir`. |
| Mean policy entropy of an iteration below `training.entropyWarn` | A warning line with the entropy, the threshold and the iteration. Training continues. |
| Fewer than 2 Valid_Policy_Records in a training batch | The normalized advantages are 0 and the policy term is 0. No error. |
| Afterstate-value manifest with a bad radius, `maxCandidates`, `valuePerspective`, layer shape above the limits, or encoding version | Rejected by the loader with the matching reason, cached at once. Bob's move with a fallback report. |
| `rl-bot` manifest with a kind other than `policy-value` or `afterstate-value`; `evo-bot` manifest with an afterstate kind | `wrong-kind`. Bob's move. |
| Afterstate value non-finite for a candidate | That candidate is dropped. If none is left, `non-finite` and Bob's move. |
| No legal candidate in the Candidate_Set | The chooser returns a pass. |
| Throughput_Gate fails | `bench_lookahead` prints the failing cell and the largest passing cell and exits with status 3. Task 26.4 stops and reports to the user. |
| Invalid `trainer` or `lookahead.*` field | `config.py` exits non-zero and names the dotted field. |
| Resume with a different `trainer` or data-changing `lookahead` field, or a checkpoint without `trainer` under `trainer: "lookahead"` | Exit non-zero with the field, the current value and the recorded value. Files unchanged. |
| CUDA out-of-memory during Afterstate_Batch generation | Halve `gameBatchWidth` once per occurrence, log it and continue. Startup exits naming `gameBatchWidth` or `lookahead.maxCandidates` when the memory estimate of B x K boards exceeds the limit. |
| Warm start needs an Evo_Bot artifact that is missing or invalid | Exit non-zero naming the file, before any self-play. |
| Warm start already recorded as done in the checkpoint | Skipped on resume. |

## Testing Strategy

**Why property-based testing applies.** The encoding, features, selection, artifact format, checksum, operators, statistics and labeling are pure functions of structured input, with round trips and universal invariants. It does not apply to UI layout, hardware speed, build output and training outcomes (strength). Those use example, integration and smoke tests, as classified in the prework.

**Libraries.** TypeScript: `vitest` with `fast-check` (already dependencies). Python: `pytest` with `hypothesis` (pinned) for Properties 27 to 30, so the Python engine, encoder, batched self-play and exporter are tested with generated inputs and not only the committed golden files (`max_examples >= 100`, derandomized seeds printed on failure). Each TypeScript property is implemented as one `fc.assert(fc.property(...))` with at least 100 runs and a comment `Feature: rl-ai-player, Property N: <title>`. Properties that run the Engine on 19x19 use fewer plies per state (0 to 40 random actions) so 100 runs stay fast.

**Generators.**
- Reachable states: `newGame({ size, lifeActivationTurn })` for size from {9, 13, 19} and `lifeActivationTurn` 1 to 10, then 0 to 40 actions chosen with a seeded rng from `legalMoves` and pass, skipping rejected ones. Learned-player properties use size 19 unless a property is about other sizes.
- Fixture models: `makeFixtureNetwork({ blocks, channels, seed })` and `makeFixtureWeights({ L, seed })` build weights from a seeded generator, bounded to keep activations finite. They produce in-memory artifacts through `exportArtifact` and `memorySource`. Tiny sizes (1 block, 8 channels) keep forward passes fast.
- Manifests: arbitrary valid manifests of both kinds (random seeds, dates, counts, sizes from {9, 13, 19}).
- Defects: a table of functions that map a valid artifact to a defective one, with the expected reason.
- Registry sources: scripted sequences of `ok`, `network-error` and `corrupt` per file and per call.
- Evolution: random populations, fitness arrays, vector lengths 20 to 50, seeds, and a pure synthetic fitness (negative squared distance to a target vector) for Properties 22 and 23.

**TypeScript unit and example tests.**
- `players.test.ts`: names, ids, order; `isLearnedPlayer`.
- `search.test.ts` additions: `handleAIRequest` for Bob, Proliferator, UCT MCTS and unknown ids equals the pre-change results for fixed states and seeds; learned dispatch with an injected ready registry; a throwing model returns a legal action; request without seed.
- `modelRegistry.test.ts`: one fetch for many concurrent `ensure` calls (Requirement 9.5), retry timing, per-player isolation.
- `GameController` and `SpectatorController` with a fake `AIClient`: player id sent on every request, undo keeps the player, restart keeps the players, fallback notice once per key, unusable-move notice uses the label.
- `GameUI` in jsdom: option order and names, default selection `uct-mcts`, experimental text next to the name after `setPlayerModelInfo`, setup note appears for size 13 and disappears for 19, default board size unchanged.
- `modelInfo.test.ts`: info parsed from a manifest, `null` for missing or invalid manifests.
- `build output` test: `vite build` into a temp directory, then assert `models/<id>/manifest.json` and `weights.bin` exist for each shipped player and that nothing from `tools/training/checkpoints` appears; an allowlist test over `public/models` (Requirements 9.4, 9.15, 9.16, 17.13).
- Cross-language golden vectors in `tools/training/fixtures/golden/` (section 8.2), generated by the TypeScript script from the Engine and `@go-life/learned`: engine cases and games, `encoder.json` (packed and expanded planes for about 120 states), expected feature vectors for a subset with a fixed weight vector, and `artifact.json` (a tiny network, its bytes, SHA-256 and TypeScript outputs for 3 positions). The vitest suite in `tools/training` checks that regeneration reproduces the committed files byte for byte (`golden:check`), that the TypeScript Engine passes its own recorded cases (guard against a stale generator), that `encodePacked` and `extractFeatures` equal the stored values, and that `buildPolicyValueModel` reproduces the stored outputs within 1e-5. The pytest suite checks `pyengine`, the Python encoder and the Python exporter against the same files (Requirements 8.3, 9.14, 17.7, 19, 21).
- `sha256.test.ts`: explicit block-edge lengths (0, 55, 56, 63, 64, 65) in addition to Property 5.

**Evolution tests (`tools/training`, vitest).** On a small configuration (population 6, `featureCount` 20, `maxTurns` 12, `tournamentRounds` 2, `anchorGames` 1): same seed gives the same final checksum, fitness values are equal with 1 and 3 workers, a run resumed from a checkpoint matches an uninterrupted run, a 1-second budget stops the run with a final checkpoint and a loadable artifact, and the exported artifact loads with `loadArtifact` (Requirement 17.10). Properties 20 to 23 cover the operators and the loop with synthetic fitness.

**Engine conformance tests (`tools/training/rl/tests/test_conformance.py`, pytest + hypothesis).** Golden engine and encoder tests, the differential test against the Node `diff-server.ts` (20 games per size in the standard run, 500 in CI, configurable by `GL_DIFF_GAMES`), the device parity test (skipped without CUDA), the `reference.py` cross-check, the legal-mask equivalence on every golden position, and the startup gate test (a corrupted golden file makes `train.py` exit non-zero naming the check). These run in the standard `pytest` command and in CI, and a failure fails the build (Requirement 17.17). A mutation test deliberately breaks one rule in a copy of `pyengine` (for example the suicide check, the capture order after Life, or the activation turn comparison) and asserts that the conformance suite fails, so that the suite is known to detect rule drift.

**Seeded openings tests (Requirement 22).**
- TypeScript (`tools/training`, vitest + fast-check): Property 31 on tiny libraries (board 9, `perSide` 1 to 6, short ply ranges, 1 and 3 workers), Property 32 with a defect table, the TypeScript half of Property 35, and Property 37 on the statistics helper. Generators: library seeds, small configurations, lists of game lengths. A smoke test generates a 19x19 library with `perSide` 2 and checks the header, `lifeActivationTurn` equal to `DEFAULT_CONFIG`, and the committed golden `openings.json` byte for byte through `golden:check`.
- Python (`rl/tests`, pytest + hypothesis): Properties 33 (against the golden file and against libraries produced by the TypeScript generator through a subprocess), 34, 35 (Python half and the golden grid) and 36 on CPU with the fixture network (1 block, 8 channels), a tiny library and games of at most 12 plies beyond the opening. The baseline case compares samples byte for byte against a run configured without the `openings` section and asserts that the library file was not opened (a path that does not exist must not raise when the share is 0).
- Example tests: mixed batch (opening and empty-board games together) in both modes; a corrupted `bodySha256`, a stale `engineVersion` and a missing file each exit non-zero naming the file; a move list with an illegal action exits naming the position index; resume with a changed library exits non-zero, resume with the same library equals an uninterrupted two-iteration run (CPU); the log line contains the six new fields and the warning appears at a fraction of 0.5; an old checkpoint without the `openings` record resumes with share 0 and refuses a positive share.
- Mutation test addition: breaking the superko history copy in `OpeningStates` installation (zeroing `hash_table` rows) makes Property 33 or the golden check fail.
- Not tested automatically: training quality with openings (the effect on the learned model is measured in training runs and reported in the README).

**Self-play performance checks (not CI gates).** `python -m tools.training.rl.bench` prints positions per second for batch widths 32, 64, 128 and 256, the Phase_Times, peak VRAM, the label propagation iteration histogram, and the ratio against `node-reference` on the same network. These numbers inform the default `gameBatchWidth`. They are recorded, and no assertion depends on them because they depend on hardware.

**RL trainer tests (`tools/training/rl/tests`, pytest).** CPU only, 1 residual block, 8 channels, 2 games of at most 12 plies, `cpuThreads = 1`:
- One iteration with the default `python-batched` backend: batched self-play, replay append, a few training steps, export, and the exported artifact loads through the TypeScript loader (smoke test). The same run with `node-reference` also produces a loadable artifact.
- Batch composition: a game played alone and the same game inside a batch of 8 give equal samples at equal width (Property 29), and replaying the recorded actions through the TypeScript Engine (via the differential server) accepts all of them.
- Phase times: the iteration log contains non-negative `phaseTimes` that sum to no more than the iteration wall-clock time, plus `positionsPerSecond` and `batchOccupancy` in [0, 1].
- Budget: a 1-second budget stops with a final checkpoint, an artifact and exit status 0.
- Resume: a run that stops after iteration 1 and resumes continues from the recorded iteration counter, and a 2-iteration run split at 1 gives the same final checksum as an uninterrupted run.
- Determinism: the same seed twice gives equal checksums.
- Worker independence (node-reference backend): self-play with 1 and 3 workers writes byte-equal sample files.
- BatchNorm folding: PyTorch eval output equals the folded export evaluated in float64 within 1e-5.
- Loss: masked occupied points and pass flag, fp32 loss under autocast.
- Bounded policy loss (Requirement 23): Properties 38 to 41 in `rl/tests/test_bounded_loss.py` with `hypothesis` (at least 100 examples each), on a fixture network (1 block, 8 channels, board 9) with generated records (random planes, actions, flags, rewards in {-1, 0, 1}, temperatures) and a reference implementation of the old loss in the test file. Property 41 compares bits. Example tests: config validation names each new field (`training.normalizeAdvantages`, `training.logpFloor`, `training.entropyWarn`); the new defaults in `config.default.json` equal the values of Requirement 23.9; the log line of one CPU iteration contains `advMean`, `advStd`, `policyCutFraction`, `policyLossMin`, `policyBound` and `entropy`; `entropy_warning` returns a line exactly when the entropy is below the threshold; a checkpoint resume with a changed `training.logpFloor`, a changed `training.normalizeAdvantages` and a checkpoint without the fields each exit non-zero naming the field and leave the files unchanged, while a changed `training.entropyWarn` resumes. Synthetic training test (Requirement 23.16): a fixture network on a fixed set of 64 records, all with reward -1 and varied actions, 200 Adam steps at the default learning rate with the default loss. The mean entropy after the steps stays above 1.0. The threshold is calibrated on the CPU when the test is written, and the same test with `normalizeAdvantages = false` and `logpFloor = -inf` is run once as a contrast and recorded in a comment (it is asserted only if it is stable). Because the value head also learns in these steps and the advantages of an all-losing batch differ only through `v`, the test uses the real `policy_value_loss` and a real optimizer step, not a simplified loss.
- Config validation (each invalid field named), checkpoint corruption cases (missing `DONE`, bad hash, wrong version), requirements pinned with `==`, memory estimate formula.
- A CUDA test marked `skipif(not torch.cuda.is_available())` runs one iteration on the GPU.

**Arena tests.** Interval and bars on fixed counts, color alternation, matchup list and default game counts, report round trip, `experimentalFromReport` cases, a tiny Bob-versus-Proliferator run twice with the same seed giving equal results, a tiny run with a UCT budget of 20 ms recording the budget in the report.

**Latency and strength verification (not part of the unit suite).** After training, `npm run arena -w tools/training` runs the benchmark and the matchups on the Reference_Machine and writes `reports/<player>.json` and `.md`. `npm run finalize` then sets the flag. The load-time (2 s) and first-move (2500 ms plus budget) limits are checked by a timed script in the same package against the committed artifacts, as measurements recorded in the report, not as CI assertions that depend on hardware.

**Run order for a release.** Run `npm run golden:check` and the Python conformance suite, generate the opening library with `npm run openings -w tools/training` (needed by RL Bot training only), then train Evo Bot and RL Bot (each about 4 hours, separately), export, run the Arena, run `finalize`, commit `public/models/*`, `reports/*` and fixtures. Continued training later starts from the checkpoint in `tools/training/checkpoints/`, which is not committed.

**Lookahead RL Bot tests (Requirements 24 to 29).**
- TypeScript (`packages/learned`, vitest + fast-check): Properties 43, 44 and 45 on fixture afterstate networks (constant and seeded random weights, board 9 and 19, reachable states from the existing generator), Property 48 (manifest round trip, export/load round trip, a defect table, the policy-value artifact still loading and still choosing `rlMove`), the TypeScript half of Property 42 and 46. `forwardBatch` equals the loop of single forward passes.
- Python (`rl/tests`, pytest + hypothesis, at least 100 examples where cheap): Property 42 and 46 against the golden afterstate file and against the Node differential server, Property 47 on random games and lambda, Property 49 on CPU with a 1-block, 8-channel network on board 9.
- Golden vectors: the generator script writes the afterstate cases (candidates, packed and expanded encodings of each afterstate, fixture network values) next to the existing golden files, and `golden:check` covers them.
- Trainer tests (CPU, tiny network): config validation and resume refusal for `trainer` and `lookahead.*`, a one-iteration smoke test whose exported artifact loads through the TypeScript loader and plays a legal move, the log line fields, the `trainer: "policy"` path unchanged (the existing tests of the policy trainer stay green), the warm start `evo-outcomes` path on a tiny game count, and the warm start skipped on resume.
- Throughput benchmark (not CI): `python -m tools.training.rl.bench_lookahead` prints and writes the table of Requirement 27 and the Throughput_Gate result.
- Latency: the existing latency benchmark runs on a lookahead fixture artifact with the default network and K = 32, and on the trained artifact after training.
- Acceptance (manual, 10 minutes on CUDA): the value loss of the first and of the last three iterations, mean chosen value, short-game fraction, white win share, positions per second, then a quick Arena of at most 20 games against Bob and at most 20 against Proliferator. The numbers are evidence of learning direction, not a statement that the strength bars are reached.
- Not property tested: the training quality, the throughput numbers and the Arena result.
