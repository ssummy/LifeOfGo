# Requirements Document

## Introduction

The game has three selectable computer players: "UCT MCTS", "Do Better Bob" and "Proliferator". This feature adds two learned computer players, both trained offline on the 19x19 board:

- "RL Bot": a reinforcement learning player that picks moves with a small convolutional policy/value network trained by self-play.
- "Evo Bot": an evolutionary learning player that picks moves by a one-ply lookahead. For every legal move it computes the resulting position with the Engine, scores that position with a linear heuristic evaluation, and plays the best-scoring move. The evaluation is a small vector of roughly 20 to 50 weights that a population-based search (evolution strategy) evolved. Evo Bot does not use a neural network.

Each trained model ships as a static model artifact that the AI worker loads in the browser. All training happens outside the browser, in separate tooling workflows. The two players share the registry entries, the artifact container format, the loader, the fallback behavior, the legal-move handling, the determinism rules, the evaluation tooling and the test approach, so the requirements below are written once for any Learned_Player and only the training workflows, the model kind and the inference method are specific to each player.

Training hardware and budget. The target training machine has an NVIDIA GeForce GTX 1660 GPU (CUDA, 6 GB VRAM, no tensor cores). The training budget is about 4 hours of wall-clock time per agent (RL Bot and Evo Bot each), configurable, and the trainer stops at the budget and writes a final Checkpoint and a Model_Artifact. RL Bot training uses the GPU for both network training and self-play, with fp32 by default. Self-play runs as batched, vectorized games in a Python port of the Engine rules (the Python_Engine), so that many games advance in parallel as tensors and network inference for all of them is one batched forward pass on the GPU. The TypeScript Engine remains the single source of truth for the rules, for evaluation and for the shipped game, and the Python_Engine is held to it by golden test vectors and differential tests (Requirements 18 to 21). The network size, batch size, self-play batch width and replay window are chosen to fit 6 GB of VRAM and the 4-hour budget. Evo Bot training is Node-only CPU evolution and does not need the GPU. The CPU fallback of the RL_Trainer keeps working but is not the target. The earlier Node self-play path is kept as a reference and fallback backend (Requirement 6, criterion 27).

Cost and strength caveats. The 19x19 board is much costlier than 9x9. Games are several times longer, each position has 361 points to score, self-play and evaluation games take far longer, and a network small enough for hand-written TypeScript inference in a browser has limited capacity. The strength targets in these requirements are goals. They are unlikely to be fully reached within 4 hours of training per agent. The requirements therefore define two levels. The minimum bar decides whether a model is labeled as a regular player or as "experimental". The target bar is the aspiration. The model that results at the end of the training budget always ships, even when it misses the minimum bar. WHEN a trained model misses the minimum bar, THE evaluation report is still produced and committed with the results, and the model ships with the manifest flag "experimental", which the UI shows next to the player name (Requirement 16). Every model is resumable: the Training_Checkpoint set allows later training to continue from where the budget stopped (Requirements 6, 7 and 16).

Existing code that this feature builds on: the player registry in `packages/client/src/ai/players.ts` (`PlayerId`, `PLAYER_IDS`, `PLAYER_NAMES`, `resolvePlayer`), the request dispatch `handleAIRequest` in `packages/client/src/ai/search.ts`, the worker entry `packages/client/src/ai/ai.worker.ts`, the heuristic players `bob.ts` and `proliferator.ts`, the Engine rules in `packages/engine/src` (`newGame`, `applyAction`, `legalMoves`, `scoreArea`), the single-player flow in `packages/client/src/controller/GameController.ts`, the AI-vs-AI flow in `packages/client/src/spectator`, saved games in `packages/client/src/controller/LocalStore.ts`, and setup and labels in `packages/client/src/ui/GameUI.ts`. The specs `.kiro/specs/do-better-bob-ai` and `.kiro/specs/proliferator-ai` describe how earlier players were registered, and this feature follows the same pattern. The existing `packages/client/scripts/arena.ts` is the model for the evaluation tooling.

Cost and strength caveats. The 19x19 board is much costlier than 9x9. Games are several times longer, each position has 361 points to score, self-play and evaluation games take far longer, and a network small enough for hand-written TypeScript inference in a browser has limited capacity. The strength targets in these requirements are goals, and training may not reach them. The requirements therefore define two levels. The minimum bar decides whether a model may ship as a regular player. The target bar is the aspiration. WHEN a trained model misses the minimum bar, THE evaluation report is still produced and committed with the results. The model then either does not ship, or ships only with the manifest flag "experimental", which the UI shows next to the player name (Requirement 16).

Measured finding that motivates seeded openings. Self-play of an untrained network on the empty 19x19 board produces almost no usable data. Measured games end at ply 17 on average. The network scatters stones, all of them die at the first Life generation (turn 15, the `DEFAULT_CONFIG` activation turn), and a lone stone on an otherwise empty board dies and recreates the empty board, so positional superko rejects that placement. The network then has no useful placement left, both sides pass, and White wins by komi. Almost every game therefore has the same outcome and a few dozen positions, and the value and policy targets carry no information about real play. By contrast, Proliferator-versus-Proliferator games run about 241 plies on average and end with about 40 stones on the board, so they are structured and informative. To fix the data, the RL_Trainer starts a configurable share of its self-play games from Opening_Positions taken partway through such games, with that share decaying over training (Requirement 22, open question 18). Evo Bot, the Arena, and the shipped game are unchanged.

Measured finding that motivates a bounded policy loss. The first full RL Bot run (4-hour budget, 100 iterations in 72 minutes, seeded openings enabled) collapsed. `policyLoss` went from about -0.4 to between -100 and -435 and the policy entropy fell to about 0.1. The Arena result of that model was 0 wins in 50 games against UCT MCTS, 35% against Do Better Bob, 30% against Proliferator and 0 wins in 100 games against Evo Bot. A 10-minute diagnostic run with `replayWindow` 20000, `openingShare` 0.9 with floor 0.5 and `entropyWeight` 0.02 kept the games long (130 to 180 plies), so stale replay data and short games were not the only cause. In that run the entropy still fell from 2.3 to 0.5 within 4 iterations and `policyLoss` reached -24. The cause is the unbounded policy term `-(z - v.detach()) * logp` in `policy_value_loss` (`tools/training/rl/train.py`). For a record with a negative advantage, the term keeps decreasing as `logp` goes to minus infinity, so the optimizer pushes already unlikely losing moves further down and concentrates the policy on a few moves. The advantages are large and have the sign of the color, because White wins 86% to 100% of the self-play games (komi) and the value loss stays at about 0.3 to 0.6, so the value head does not explain the result. Requirement 23 bounds the policy term. Evo Bot, the Arena, the Model_Artifact format and the shipped game are unchanged.

Open questions for the user to confirm. Each has a default that these requirements already assume. Please confirm or change them during review.

1. **Board size.** Default: 19x19 is the only Supported_Size. Every other size falls back to Do Better Bob with a UI notice. Alternative: also train 9x9 and 13x13 models, which are cheaper and more likely to reach the strength bars, at extra training and shipping cost.
2. **RL algorithm.** Default: self-play with a policy/value network trained by policy-gradient and value targets, played at inference time by a single forward pass without tree search. Self-play moves are sampled from the network policy with a temperature, without tree search, to keep 19x19 self-play affordable. Alternatives: network plus MCTS during self-play and inference (stronger, far slower on 19x19, more code), or a linear model (weaker, smaller).
3. **Model architecture.** Default for RL Bot: a fully convolutional, shared-weight network, so that the parameter count and the inference cost do not depend on the board size: a stem plus at most 4 residual blocks of at most 32 channels, with a policy head (one score per point plus a pass score from global pooling) and a value head. Fully connected layers over the whole board are not used. The training default (fits 6 GB VRAM, fp32): batch size 256, at most 4 residual blocks of 32 channels, and a replay window of the most recent 200,000 samples (superseded by open question 19: 20,000 samples); these are configuration values. Default for Evo Bot: no neural network. Evo Bot uses a linear heuristic evaluation with a configurable number of weights between 20 and 50 (default 32), and a one-ply lookahead.
4. **Training language (decided: Python port added).** Default for RL Bot: self-play game generation and network training both in Python with PyTorch on the GPU, using a Python port of the Engine rules (the Python_Engine) that plays many games in parallel as tensors, so that network inference during self-play runs on the GPU and self-play is no longer CPU-bound in Node. The port is a second implementation of the rules, so it carries a conformance risk. That risk is controlled by a hard requirement: the Python_Engine must match the TypeScript Engine exactly, verified by golden test vectors and differential tests generated from the TypeScript Engine and run in the test suite and in CI (Requirements 19 and 21). The TypeScript Engine stays the source of truth for the game, the Arena and the shipped inference. The Node self-play path stays available as a reference and fallback backend. Default for Evo Bot: everything in Node/TypeScript on the Engine, because evolution needs only forward position evaluations and no gradients. Alternative for RL Bot: everything in TypeScript with a hand-written trainer (one language, much slower training), or keeping Node self-play only (no port, GPU idle during self-play).
5. **Hardware and training budget (decided).** The user has a GeForce GTX 1660 (CUDA, 6 GB VRAM, no tensor cores). RL Bot trains on this GPU in fp32 by default; automatic mixed precision is allowed only where it is validated to be numerically safe, because the GPU has no tensor cores. The self-play volume per iteration is sized for the batched Python_Engine self-play to complete within the budget (default 256 games per iteration played as one or more batches, with a configurable batch width; the batch width is limited by VRAM). The training budget is about 4 hours of wall-clock time per agent (default 14,400 seconds, configurable), and the trainer stops at the budget and writes a final Checkpoint and Model_Artifact. Evo Bot uses no GPU by default: it runs as Node-only CPU evolution and the GPU is not required. CPU fallback for the RL_Trainer keeps working but is not the target and will train a much weaker model in 4 hours. Determinism is guaranteed in CPU mode only, and GPU runs are best effort (GPU floating-point results and kernel selection may differ from the CPU, so a GPU run can choose different moves than a CPU run with the same Seed; the rules themselves are integer logic and are identical on both devices). A run that stops at the time budget is deterministic only in its generated data and model for a fixed number of iterations, not for a fixed wall-clock time.
6. **Inference runtime.** Default: a small hand-written TypeScript forward pass over Float32 weights for RL Bot and a hand-written one-ply evaluation for Evo Bot, with no new runtime dependency in the client bundle. Alternative: `onnxruntime-web` (supports larger models, adds a large dependency and WASM assets).
7. **Model size cap.** Default: at most 1 MB for the shipped RL Bot artifact (about 250,000 Float32 weights) and at most 16 KB for the shipped Evo Bot artifact (a vector of at most 50 weights is about 200 bytes plus the manifest). The shipped inference artifact is separate from the larger training checkpoint (open question 16). Alternative: 2 MB for RL Bot, at the cost of a slower forward pass on 19x19.
8. **Latency budget.** Default: 100 ms per move on a 19x19 board, stated as a target to be measured and not as a guarantee. RL Bot needs one forward pass over 361 points, and a hand-written TypeScript convolution may exceed 100 ms for the largest allowed network. Evo Bot needs one Engine `applyAction` and one feature extraction for each of up to 361 legal moves, which may also exceed 100 ms. The budget is a configuration value. If the measured latency exceeds the budget, either the model is made smaller or cheaper (for example, Evo Bot evaluates only a configured number of candidate moves) or the budget is raised to a new value recorded in the evaluation report (candidate ceiling: 300 ms). Please confirm what ceiling is acceptable.
9. **Win-rate bars.** Default, on 19x19 with alternating colors:

   | Player | Opponent | Minimum bar (ship) | Target bar (goal) |
   | --- | --- | --- | --- |
   | RL Bot | Do Better Bob | 50% | 55% |
   | RL Bot | Proliferator | 50% | 55% |
   | RL Bot | UCT MCTS at 3000 ms | 25% | 40% |
   | Evo Bot | Do Better Bob | 40% | 50% |
   | Evo Bot | Proliferator | 40% | 50% |
   | Evo Bot | UCT MCTS at 3000 ms | 10% | 25% |

   These bars are goals and are unlikely to be fully reached within 4 hours of training per agent. Missing a minimum bar does not block shipping; it makes the model "experimental". The Evo Bot bars are lowered from the earlier values because a 20 to 50 weight heuristic with one-ply lookahead is weaker than an evolved network; please confirm. The win rate is the point estimate over the configured number of games, and the report also gives a 95% confidence interval. Alternative: require parity with UCT MCTS (unlikely to be reachable on 19x19).
10. **Evaluation game counts and time cost.** Default: 100 games per matchup against Do Better Bob, Proliferator and the other learned player, and 50 games against UCT MCTS at 3000 ms, because a 19x19 game against a 3000 ms searcher can take several minutes of wall-clock time (for example, 150 UCT moves at 3 s is about 7.5 minutes per game, so 50 games take about 6 hours on one core). The Arena runs games in parallel across a configurable number of processes and prints an estimated wall-clock time before it starts. With 50 games the 95% confidence interval is about plus or minus 14 percentage points, which the report states. Alternative: 100 games against UCT MCTS with a shorter budget (for example 1000 ms) as an additional reported matchup.
11. **Fallback.** Default: when the model is unavailable or the board size is unsupported, the learned player plays Do Better Bob moves and the UI shows a notice.
12. **Display names and ids.** Default: id `rl-bot` with display name "RL Bot", and id `evo-bot` with display name "Evo Bot" (you may rename it, for example to "Darwin"). The order in lists is "UCT MCTS", "Do Better Bob", "Proliferator", "RL Bot", "Evo Bot".
13. **Evolutionary approach (decided).** Evo Bot evolves a vector of 20 to 50 (default 32) heuristic evaluation weights, not neural network weights. The features describe the position after a candidate move and its Life generation: own and enemy piece counts, liberties and group counts, Life outcomes (own and enemy pieces surviving, dying, and born in the next generation), and territory and center proximity. The default evolution uses a population of 64 individuals (configurable), fitness from tournament games within the population plus a fixed number of games against Do Better Bob as an anchor, truncation or tournament selection with elitism, uniform crossover, and Gaussian mutation. It stays on 19x19. It is much cheaper than neuroevolution, likely weaker, and similar in kind to Do Better Bob and Proliferator.
14. **Artifact location.** Default: the shipped inference models are committed to the repository under `packages/client/public/models/` and fetched by the worker at first use. The larger training checkpoints are kept outside the browser bundle under a training directory (default `tools/training/checkpoints/`), are not served by the client build, and are not subject to the browser size cap. Alternative: Git LFS or a release asset for either.
15. **Experimental release (decided).** The model that results at the end of the training budget always ships. When it misses its minimum bar, it ships flagged "experimental" in the manifest and the UI. The earlier "do not ship" rule is removed.
16. **Resumable training (decided).** Each trainer writes a Training_Checkpoint that contains everything needed to continue training later. Continued training resumes from the last Training_Checkpoint, and the budget of a continued run is counted from the resume. Open: please confirm the default checkpoint size expectations (RL replay buffer of 200,000 samples may take several hundred MB on disk, which is acceptable only outside the repository bundle; the default is to git-ignore the training directory).
17. **Python engine port and GPU self-play (decided).** The user chose to add a Python port of the Engine rules so that RL Bot self-play runs batched on the GPU (GTX 1660). The port covers placement, Go captures, the suicide rule, the positional superko repetition rule of the Engine, Life generation, the life activation turn, scoring and game end, and legal moves. The TypeScript Engine is the source of truth. Exact equivalence is enforced by golden vectors generated from the TypeScript Engine (positions, actions, resulting states, legal move sets, outcomes, and encoder outputs) and by seeded differential tests, run in the test suite and in CI. Realistic expectations: the port speeds up self-play mainly by batching network inference and by running the rules on tensors; the gain depends on how well captures (flood fill), superko checks and Life generation vectorize on the 19x19 board, and the Python_Engine may be slower per game than the TypeScript Engine on the CPU. The risks (VRAM, vectorization complexity, GPU-versus-CPU floating-point differences) are listed in the design.
18. **Seeded openings (decided, option 2).** Self-play from the empty board degenerates for an untrained network (measured: games end at ply 17 on average, see the Introduction). The user chose to start a share of RL self-play games from Opening_Positions instead. An Opening_Library is generated offline in Node and TypeScript by playing seeded Proliferator-versus-Proliferator games (and optionally Bob-versus-Proliferator games) on the TypeScript Engine, and storing positions as move lists sampled at plies from 20 to 120 by default, so that the superko history is preserved. Defaults: 2000 positions per side to move, an `openingShare` that starts at 0.5 and decays linearly to a floor over training iterations, and a sampled ply range of 20 to 120 that includes plies after the Life activation turn of `DEFAULT_CONFIG`. The python-batched and node-reference backends both support it. Alternatives that were not chosen: random-stone openings (cheap, but they still die at the first Life generation), supervised pretraining on Proliferator moves (a separate training stage and a different loss), and a curriculum on `maxTurns` (does not fix the empty-board collapse). Open for review: the default start share (0.5), the floor (0.1) and the decay length (40 iterations). These defaults are superseded by open question 19, which sets 0.9, 0.5 and 200.
19. **Bounded policy loss (decided, option A).** The user approved bounding the policy term of the RL_Trainer loss (see the measured finding in the Introduction). Two changes apply to the policy term only: a per-batch advantage normalization (subtract the mean, divide by the standard deviation plus a small constant) behind `training.normalizeAdvantages` (default true), and a log-probability floor `training.logpFloor` (default `log(0.001)`, about -6.9) below which a record with a negative normalized advantage contributes no gradient. The policy loss is then bounded below by the product of the largest absolute normalized advantage and the absolute floor. New defaults suit on-policy learning: `training.replayRatio` 1, `training.learningRate` 3e-4, `training.replayWindow` 20000 (about two iterations of samples), `openings.openingShare` 0.9, `openings.openingShareFloor` 0.5, `openings.decayIterations` 200, and `iterations` 1000, so that the 4-hour budget is the stopping rule. The earlier defaults of open question 3 (replay window 200,000), of open question 18 and of the design (learning rate 1e-3, replay ratio 2) are superseded. A new `training.entropyWarn` (default 0.5) triggers a warning line. Alternatives that were not chosen: a larger entropy weight alone (the diagnostic run shows that it only delays the collapse), a KL penalty against the previous policy (more code and a second forward pass), and a PPO-style clipped ratio (needs the old log-probabilities in the replay record and several epochs per batch). A checkpoint written with the old loss cannot be resumed (Requirement 23.13), so the previous `rl-bot` run must be restarted in a new checkpoint directory. Training to the strength bars of open question 9 stays a goal and is not guaranteed by this change.

Measured findings that motivate the lookahead RL Bot (Requirements 24 to 29). Two full RL Bot runs with the policy-gradient trainer did not produce a competitive player:

- Old loss (4 hours, 100 iterations): collapsed, with `policyLoss` down to -435 and entropy about 0.1. Arena: 0 wins in 50 games against UCT MCTS, 35% against Do Better Bob, 30% against Proliferator and 0 wins in 100 games against Evo Bot. This is the shipped `rl-bot` model, marked experimental.
- Bounded loss of Requirement 23 (4 hours, 159 iterations, about 20,000 games): stable, but the entropy stayed between 5.25 and 5.5, which is close to uniform over about 300 candidate points. A quick Arena gave 11% against Do Better Bob, 6% against Proliferator and 0 wins in 20 games against Evo Bot. This model is not shipped.
- White wins 86% to 99% of the self-play games (komi 6.5), so one win or loss per game carries little information about the quality of any single move.
- Evo Bot (one-ply lookahead through the Engine, about 32 weights, Bob-like prior) beats Do Better Bob in 96% of games, Proliferator in 97% and UCT MCTS in 24%.

The user approved a change of the RL Bot design. RL Bot becomes an afterstate value player, a "lookahead RL Bot". For every candidate move the player applies the move with the Engine (the afterstate), scores terminal results like Evo Bot, evaluates every other afterstate with a small value network, and plays the best-scoring candidate. The Engine, not the network, then handles captures and Life, and the candidates of one position are compared with each other, so a constant color or komi bias of the value cancels in the comparison. The policy-gradient trainer and the policy-value artifact stay available, and the manifest kind selects the chooser. Evo Bot, the Engine rules and the strength bars of open question 9 are unchanged.

Open questions for the lookahead RL Bot. Each has a default that Requirements 24 to 29 assume. Please confirm or change them during review.

20. **Value perspective (decided default).** The afterstate is encoded with the unchanged `enc-v1` encoding, which is relative to the player to move in that position, that is the opponent of the player who just moved. The network output is a value in [-1, 1] (tanh) for the player to move in the afterstate, and the score of a candidate is the negated value. The alternative, encoding from the mover's perspective, would need a new encoding version and new golden vectors for no gain in expressiveness.
21. **Network size and candidate cap (decided default).** Default network: stem plus 2 residual blocks of 16 channels and the existing value head (about 7 times fewer multiply-adds than the 4-block 32-channel network, which needs about 20 ms per forward pass on 19x19 in TypeScript, so roughly 3 ms for this one). Default `maxCandidates` for play: 32, which costs roughly 32 forward passes, about 100 ms, so the latency benchmark (target 100 ms, ceiling 300 ms, 95th percentile) may force a smaller cap or network. Training may use a smaller cap (default 16) than play. Alternative: 48 candidates, which is likely over the 100 ms target on the Reference_Machine.
22. **Exploration (decided default).** Softmax over the candidate scores with a temperature that decays linearly over training iterations from 0.5 to 0.1, and a winning terminal candidate always played. Reason: the choice is proportional to the value gaps, so near-equal moves are explored and clearly worse moves are rarely played. Epsilon-greedy would play a uniformly random candidate, which is a blunder in most positions and makes games noisy. Alternative: epsilon-greedy with epsilon 0.1.
23. **Value target (decided default).** TD(lambda) with lambda 0.8 and discount 1 on the chosen afterstates, with the exact game result at the end of the game. Reason: Monte Carlo targets carry the full game noise of one result per game (lambda 1), which is the weakness measured above, and one-step targets (lambda 0) need an accurate value network to start. Lambda 0.8 mixes bootstrapped values, which are informative where the network is already good, with the outcome. Alternative: Monte Carlo targets, which are simpler and unbiased.
24. **Trainer selection (decided default).** A new `trainer` config field with the values "lookahead" (default) and "policy". The policy trainer, its checkpoints and its loss stay unchanged and selectable. A checkpoint without the field counts as "policy". Open: please confirm that "lookahead" should be the default.
25. **Warm start (decided default: off).** Optional fitting of the value network before self-play, either to Evo Bot's evaluation or to the outcomes of Evo-versus-Evo games, for a configurable number of steps (default 0). Trade-off: a warm start gives the network a useful starting point, so the first self-play games are not near-random, but it costs Node game generation time and biases the early policy toward Evo Bot's style and strength. Seeded openings (Requirement 22) already address the degenerate start, so the default is off, and the acceptance run may try it.
26. **Throughput gate (decided default).** Batched afterstate generation multiplies Engine work by the candidate count per ply. An early measurement (Requirement 27) decides before the full trainer is built: if fewer than 2000 games fit in 4 hours at the default batch width and training candidate cap, the cap or the width is reduced and the result is reported to the user.

## Glossary

- **Game**: The Go-Life game, whose rules are implemented by the Engine.
- **Engine**: The `@go-life/engine` package, which resolves actions with `applyAction` and lists legal placements with `legalMoves`.
- **UCT_MCTS_Player**: The existing computer player that uses Monte Carlo tree search. Its display name is "UCT MCTS".
- **Bob**: The existing computer player whose display name is "Do Better Bob".
- **Proliferator**: The existing computer player whose display name is "Proliferator".
- **RL_Bot**: The new reinforcement learning computer player with the identifier "rl-bot" and the display name "RL Bot".
- **Evo_Bot**: The new evolutionary learning computer player with the identifier "evo-bot" and the display name "Evo Bot". It plays by a one-ply lookahead scored with the Heuristic_Evaluator.
- **Learned_Player**: Either RL_Bot or Evo_Bot. A requirement that names Learned_Player applies to each of the two players separately.
- **Computer_Player**: Any one of the UCT_MCTS_Player, Bob, Proliferator, RL_Bot, or Evo_Bot.
- **Supported_Size**: A board size that a Model_Artifact is trained for and lists in its Model_Manifest. The only Supported_Size in the first release is 19.
- **Convolutional_Network**: A neural network whose layers apply the same weights at every board point, so that the parameter count does not depend on the board size.
- **Policy_Value_Network**: The Convolutional_Network of RL_Bot. It maps an encoded board position to a score for every board point plus pass, and to one value estimate of the expected outcome for the side to move.
- **Feature_Vector**: The ordered list of numeric features that the Feature_Extractor computes for a position after a candidate move, with a configurable length between 20 and 50 (default 32). The features include own and enemy piece counts, liberties and group counts, Life generation outcomes (own and enemy pieces surviving, dying, and born in the next generation), and territory and center proximity.
- **Feature_Extractor**: The versioned function that maps an Engine game state, resulting from a candidate move, to a Feature_Vector.
- **Heuristic_Evaluator**: The model of Evo_Bot. It scores a position as the dot product of a Weight_Vector and the Feature_Vector, and has no neural network.
- **Weight_Vector**: The evolved Float32 vector of evaluation weights, with the same length as the Feature_Vector.
- **One_Ply_Search**: The Evo_Bot move choice. The Evo_Bot applies each legal move with the Engine, including the Life generation that follows, scores the resulting state with the Heuristic_Evaluator, and plays the move with the highest score.
- **Model_Artifact**: The file or files that hold the shipped inference weights and metadata for one Learned_Player. It excludes the Training_Checkpoint.
- **Model_Manifest**: The metadata stored with the Model_Artifact: format version, model kind ("policy-value" or "heuristic-weights"), the owning player identifier, Supported_Sizes, input encoding version (RL_Bot) or feature set version (Evo_Bot), layer shapes (RL_Bot) or Weight_Vector length (Evo_Bot), weight byte length, weight checksum, training seed, training date, the experimental flag, the training iteration or generation reached, and the Size_Cap.
- **Size_Cap**: The maximum total byte size of a Model_Artifact, which is 1 MB for RL_Bot and 16 KB for Evo_Bot by default.
- **Inference_Engine**: The browser-side code that loads a Model_Artifact and evaluates the model. One loader and manifest verifier serves both Learned_Players, with a network forward pass for RL_Bot and the One_Ply_Search for Evo_Bot.
- **Training_Budget**: The configurable wall-clock time that a trainer runs before it stops, with a default of 14,400 seconds (about 4 hours) per agent.
- **Training_Directory**: The directory of the repository tooling, outside the client bundle and outside `packages/client/public`, where Training_Checkpoints are stored.
- **Training_Checkpoint**: The complete set of files that a trainer writes so that training can continue later, including the Checkpoint contents defined below. It is separate from the Model_Artifact and is not served to the browser.
- **Latency_Budget**: The target time per move of a Learned_Player on the 19x19 board with the model loaded. The default is 100 ms, and the value is a configuration constant.
- **Reference_Machine**: The machine on which latency and evaluation are measured. The report records its CPU model, core count, browser or Node version, and operating system.
- **RL_Trainer**: The offline tooling that produces the RL_Bot Model_Artifact. It is not part of the browser bundle.
- **Self_Play_Generator**: The RL_Trainer component that plays games between copies of the current Policy_Value_Network and records training samples. Its default backend is Batched_Self_Play on the Python_Engine, and its reference backend is Node_Reference_Self_Play on the Engine.
- **Python_Engine**: The Python port of the Engine rules used by the RL_Trainer. It implements placement, Go captures, the suicide rule, the positional superko repetition rule, Life generation, the life activation turn, scoring, game end and legal moves, and it represents a batch of games as numpy or torch tensors. It is not part of the browser bundle.
- **Batched_Self_Play**: Self-play in which many games advance in lockstep as tensors of one Game_Batch, and one forward pass of the Policy_Value_Network on the selected device evaluates the current position of every active game in the batch.
- **Game_Batch**: The set of games that the Python_Engine holds as one set of tensors and advances together. Its width (number of games) is configurable.
- **Node_Reference_Self_Play**: The self-play backend that plays one game at a time on the TypeScript Engine in Node worker threads and writes Training_Samples to files. It is kept as a reference and fallback.
- **Golden_Vectors**: Versioned data files generated by a script that runs the TypeScript Engine and the shared `@go-life/learned` encoder. They contain positions, actions, resulting states, legal move sets, game outcomes, and encoder outputs, and they are the expected values for the Python_Engine and the Python encoder.
- **Conformance_Suite**: The tests that check the Python_Engine and the Python encoder against the Golden_Vectors and against seeded differential runs of the TypeScript Engine.
- **Differential_Test**: A test that applies the same sequence of actions to the TypeScript Engine and to the Python_Engine from the same initial position and compares every resulting state, legal move set and outcome.
- **Phase_Times**: The wall-clock seconds of each phase of a training iteration: self-play (split into network inference, engine stepping and sample writing), network training, checkpointing and export.
- **Training_Sample**: One recorded position, the move chosen, and the final game outcome from the viewpoint of the side to move.
- **Reward**: The outcome value assigned to a finished game for each side: +1 for a win, -1 for a loss, and 0 for a draw, based on the Engine result.
- **Advantage**: For one Training_Sample, the Reward minus the value head output of the same position, with the value output treated as a constant (no gradient).
- **Valid_Policy_Record**: A Training_Sample of a training batch whose recorded action is a candidate of its own mask (an unoccupied point, or a pass where the pass flag is set). Only Valid_Policy_Records enter the policy term and the entropy mean.
- **Normalized_Advantage**: The Advantage of a Valid_Policy_Record after subtracting the mean and dividing by the standard deviation plus a small constant, both computed over the Valid_Policy_Records of the batch.
- **Logp_Floor**: The value of `training.logpFloor`, a log-probability at or below 0. A Valid_Policy_Record with a negative Normalized_Advantage whose log-probability is below the Logp_Floor is a Floor_Cut_Record.
- **Floor_Cut_Record**: A Valid_Policy_Record that contributes no gradient to the policy term because of the Logp_Floor.
- **Policy_Loss**: The policy term of the RL_Trainer loss, the mean over Valid_Policy_Records of the negative product of the Advantage (normalized when `training.normalizeAdvantages` is true) and the log-probability.
- **Evolution_Trainer**: The offline tooling in Node and TypeScript that produces the Evo_Bot Model_Artifact on the CPU. It is not part of the browser bundle.
- **Individual**: One candidate Weight_Vector for the Heuristic_Evaluator in the Evolution_Trainer population.
- **Population**: The set of Individuals of one generation.
- **Fitness**: The score of an Individual, computed as its win share over the games that the Evolution_Trainer plays for it in one generation (win counts 1, draw counts 0.5, loss counts 0).
- **Checkpoint**: A file or set of files written by a trainer into the Training_Directory that holds all state needed to continue training: the format and code version, the configuration, the iteration or generation counter, the elapsed training time, the state of every pseudo-random number generator, and the model state. For the RL_Trainer the model state is the network weights, the optimizer state, and the replay and self-play state (the retained Training_Samples and the self-play game index). For the Evolution_Trainer the model state is the full Population with Fitness values and the best Individual.
- **Legal_Action**: A pass, or a placement that the Engine accepts for the current state.
- **Fallback_Player**: Bob, which a Learned_Player uses when the model cannot be used.
- **Arena**: The offline evaluation tool that plays two Computer_Players against each other and reports results.
- **Minimum_Bar**: The win rates in open question 9 that a model must reach to ship without the experimental label.
- **Target_Bar**: The win rates in open question 9 that training aims for.
- **AI_Request**: The message sent to the worker that asks a Computer_Player for a move.
- **AI_Worker**: The Web Worker that runs `handleAIRequest`.
- **Setup_Screen**: The UI screen where the user picks a game mode, team, and options.
- **Spectator_Mode**: The mode in which two Computer_Players play each other and the user watches.
- **Saved_Game**: A game persisted in local storage that records which Computer_Player is in use.
- **Computer_Label**: Any text in the UI that names a computer opponent.
- **Seed**: An unsigned 32-bit integer that initializes a pseudo-random number generator.
- **Opening_Position**: A game position that the Opening_Generator stores as the list of accepted actions from `newGame` to that position (a move list), together with the side to move and the ply count. The move list preserves the superko history, which a board snapshot would lose.
- **Opening_Library**: The versioned file of Opening_Positions that the Opening_Generator writes, with a header that records the library format version, the `engineVersion` hash, the seeds, the configuration, the agent mix, the ply range and the counts.
- **Opening_Generator**: The Node and TypeScript tool in `tools/training` that plays seeded games between Proliferator and Bob agents on the TypeScript Engine and writes the Opening_Library.
- **Opening_Loader**: The Python component of the RL_Trainer that reads an Opening_Library, verifies it, and rebuilds the full Game_Batch state of every Opening_Position by replaying its move list through the Python_Engine.
- **Opening_Share**: The fraction of the self-play games of one iteration that start from an Opening_Position instead of the empty board. It follows a decay schedule over the training iterations.
- **Network_Ply**: A ply that the Policy_Value_Network chooses during self-play, as opposed to a ply that belongs to an Opening_Position.

- **Afterstate**: The Engine game state that `applyAction` returns for a candidate move, including the Life generation that the move triggers.
- **Afterstate_Value_Network**: The value-only Convolutional_Network of the lookahead RL_Bot. It maps the `enc-v1` encoding of an Afterstate to one value in [-1, 1] for the player to move in that Afterstate.
- **Value_Perspective**: The convention that the Afterstate is encoded for the player to move in the Afterstate (the opponent of the mover) and that the score of a candidate is the negated network value.
- **Candidate_Set**: The placements that the Evo_Bot candidate generator returns for a state (empty points within the search radius of any stone, ranked by occupied neighbors and then center distance, capped at `maxCandidates`), plus a pass when the RL_Bot pass rule allows it.
- **Lookahead_Chooser**: The inference code that plays the lookahead RL_Bot move from a Candidate_Set, the Engine and the Afterstate_Value_Network.
- **Lookahead_Trainer**: The mode of the RL_Trainer (config field `trainer` equal to "lookahead") that trains the Afterstate_Value_Network by batched self-play and TD(lambda) targets. The mode "policy" is the earlier policy-gradient RL_Trainer.
- **Afterstate_Batch**: The B x K set of Afterstates (B games, up to K candidates each) that the Python_Engine generates for one ply of a Game_Batch.
- **Throughput_Gate**: The decision rule of Requirement 27 that compares the estimated number of self-play games per 4 hours with a minimum.
- **Warm_Start**: The optional fitting of the Afterstate_Value_Network to Evo_Bot data before self-play (Requirement 28).

## Requirements

### Requirement 1: Register the Learned_Players

**User Story:** As a player, I want computer players named "RL Bot" and "Evo Bot", so that I can face opponents that learned the game by self-play and by evolution.

#### Acceptance Criteria

1. THE Game SHALL identify RL_Bot with the player identifier "rl-bot" and the display name "RL Bot".
2. THE Game SHALL identify Evo_Bot with the player identifier "evo-bot" and the display name "Evo Bot".
3. THE Game SHALL show the display name of a Learned_Player in every Computer_Label that refers to that player.
4. THE Game SHALL list the Computer_Players in the order "UCT MCTS", "Do Better Bob", "Proliferator", "RL Bot", "Evo Bot" wherever Computer_Players are listed.
5. WHEN a Computer_Player identifier is validated, THE Game SHALL accept "rl-bot" and "evo-bot" as valid.
6. WHERE a Computer_Player identifier is missing, unknown, or malformed, THE Game SHALL resolve that identifier to the UCT_MCTS_Player.

### Requirement 2: Select a Learned_Player in single-player mode

**User Story:** As a player, I want to choose RL Bot or Evo Bot as my opponent in single-player mode, so that I can play against either.

#### Acceptance Criteria

1. WHERE the mode "Play the computer" is selected, THE Setup_Screen SHALL offer "UCT MCTS", "Do Better Bob", "Proliferator", "RL Bot" and "Evo Bot" as the opponent choices.
2. WHERE the mode "Play the computer" is selected and the player makes no choice, THE Setup_Screen SHALL preselect "UCT MCTS".
3. WHEN a single-player game starts with a Learned_Player selected, THE Game SHALL use that Learned_Player for every computer move in that game.
4. WHILE a single-player game with a Learned_Player is in progress, THE Game SHALL display the name of that Learned_Player as the opponent, including in the thinking message and in any fallback notice.
5. WHEN the player undoes a move in a single-player game against a Learned_Player, THE Game SHALL keep that Learned_Player selected.

### Requirement 3: Select a Learned_Player in AI-vs-AI mode

**User Story:** As a spectator, I want to choose RL Bot or Evo Bot for either side in AI-vs-AI mode, so that I can watch them play the other computer players or each other.

#### Acceptance Criteria

1. WHERE the mode "Watch AI vs AI" is selected, THE Setup_Screen SHALL offer "RL Bot" and "Evo Bot" for the Black side and for the White side independently, in addition to the existing choices.
2. WHILE Spectator_Mode is active, THE Game SHALL display the name of the selected Computer_Player next to each team label, including "RL Bot" and "Evo Bot" when selected.
3. WHEN a Spectator_Mode game restarts, THE Game SHALL use the same Computer_Player for each side as in the previous game.
4. WHEN it is a side's turn in Spectator_Mode and that side uses a Learned_Player, THE Game SHALL request the move from that Learned_Player.

### Requirement 4: Persist Learned_Players in Saved_Games

**User Story:** As a player, I want a saved game against RL Bot or Evo Bot to resume against the same player, so that my game continues unchanged.

#### Acceptance Criteria

1. WHEN a game with a Learned_Player as a Computer_Player is saved, THE Game SHALL record the identifier of that Learned_Player in the Saved_Game.
2. WHEN a Saved_Game that records "rl-bot" or "evo-bot" is loaded, THE Game SHALL use the matching Learned_Player for the corresponding side.
3. WHEN a Saved_Game created before this feature is loaded, THE Game SHALL use the same Computer_Players as before this feature.
4. IF a Saved_Game records an unknown Computer_Player identifier, THEN THE Game SHALL use the UCT_MCTS_Player for that side.

### Requirement 5: Worker dispatch

**User Story:** As a developer, I want Learned_Player requests to flow through the existing worker path, so that the page stays responsive and the other players are unchanged.

#### Acceptance Criteria

1. WHEN an AI_Request identifies a Learned_Player, THE AI_Worker SHALL dispatch the request to the algorithm of that Learned_Player.
2. WHEN an AI_Request identifies the UCT_MCTS_Player, Bob, or Proliferator, THE AI_Worker SHALL dispatch it to the same algorithm as before this feature.
3. IF an AI_Request names an unknown Computer_Player, THEN THE AI_Worker SHALL use the UCT_MCTS_Player.
4. IF the algorithm of a Learned_Player throws an error, THEN THE AI_Worker SHALL return a pass action in the same way as for the other Computer_Players.
5. WHEN a move request for a Learned_Player does not return within the existing timeout, THE Game SHALL apply the existing fallback behavior.

### Requirement 6: RL_Trainer pipeline and self-play on 19x19

**User Story:** As a developer, I want a documented offline pipeline that trains RL Bot by self-play on 19x19, so that I can regenerate and improve the model with a bounded compute cost.

#### Acceptance Criteria

1. THE RL_Trainer SHALL live outside the browser bundle, in a dedicated tooling directory of the repository, with its own documented run instructions.
2. THE Self_Play_Generator SHALL play games on a 19x19 board between copies of the current Policy_Value_Network, using the Python_Engine for all rule resolution in Batched_Self_Play by default.
3. THE Self_Play_Generator SHALL record one Training_Sample per position, containing the encoded position, the move chosen, and the Reward for the side to move, where the encoded position is bit-identical to the output of the `@go-life/learned` position encoding for the same game state (Requirement 21).
4. THE RL_Trainer SHALL define the Reward from the Engine game result as +1 for a win, -1 for a loss, and 0 for a draw.
5. THE RL_Trainer SHALL train the Policy_Value_Network in Python with PyTorch on Training_Samples that the Self_Play_Generator passes in memory to the replay buffer, without a Node process in the main training loop.
6. THE RL_Trainer SHALL repeat self-play generation and network training for a configurable number of iterations or until the Training_Budget is used, whichever comes first, using the latest network for each new round of self-play.
7. THE RL_Trainer SHALL accept a Seed and use it to initialize every pseudo-random number generator in self-play (including the per-game move sampling streams), network initialization, and sample shuffling.
8. WHEN the RL_Trainer runs twice in CPU mode on the same machine with the same Seed, the same configuration, the same dependency versions, and the same configured number of iterations, THE RL_Trainer SHALL produce Model_Artifacts with identical Model_Manifest checksums.
9. THE RL_Trainer SHALL list every Python and Node dependency with a pinned version in a lockfile or requirements file.
10. THE RL_Trainer SHALL write the Seed, the configuration, and per-iteration statistics (games played, average game length, win share by color, training loss, wall-clock time, and the Phase_Times) to a log file.
11. IF a self-play game reaches a configurable maximum turn count, THEN THE Self_Play_Generator SHALL score the game with `scoreArea` and assign the Reward from that score.
12. IF the RL_Trainer receives an invalid configuration, THEN THE RL_Trainer SHALL exit with a non-zero status and a message that names the invalid field.
13. THE Self_Play_Generator SHALL run games in parallel as Game_Batches of a configurable width, and the samples that a game records SHALL depend only on the Seed, the game index, the network weights, and the configured Game_Batch width, so that the number of games that finish early or share a batch does not change the result of a game; WHERE the Node_Reference_Self_Play backend is selected, THE Self_Play_Generator SHALL depend on the Seed, the game index, and the network weights only, independent of the number of worker processes.
14. WHEN the RL_Trainer starts, THE RL_Trainer SHALL print the configured self-play games per iteration, the configured maximum turn count, and an estimated wall-clock time per iteration computed from a short timed sample of self-play.
15. THE RL_Trainer SHALL write a Training_Checkpoint into the Training_Directory at the end of every iteration and at a configurable interval of minutes, containing the network weights, the optimizer state, the replay and self-play state, the state of every pseudo-random number generator, the iteration counter, the elapsed training time, the configuration, and the format and code version.
16. WHEN the RL_Trainer is started with a Training_Checkpoint, THE RL_Trainer SHALL resume from the last complete Training_Checkpoint and continue training, and, in CPU mode with the same configured number of iterations, produce a final Model_Artifact with the same checksum as an uninterrupted run with the same Seed and configuration.
17. WHERE a CUDA GPU is available, THE RL_Trainer SHALL train the network on the GPU and SHALL run the network inference of Batched_Self_Play on the GPU, and the target hardware is a GeForce GTX 1660 with 6 GB of VRAM.
18. WHILE no CUDA GPU is available, THE RL_Trainer SHALL train the network on the CPU as a supported fallback that is not the target.
19. THE RL_Trainer SHALL export a Model_Artifact whose network satisfies the architecture limits and the Size_Cap in Requirement 9 and Requirement 14, and SHALL exit with a non-zero status and a message when the configured network exceeds either limit.
20. THE RL_Trainer SHALL accept a configurable Training_Budget with a default of 14,400 seconds of wall-clock time.
21. WHEN the Training_Budget is used, THE RL_Trainer SHALL finish the current step, write a final Training_Checkpoint, export the Model_Artifact of the latest network, and exit with status zero.
22. THE RL_Trainer SHALL default to fp32 arithmetic on the GPU, and WHERE automatic mixed precision is enabled by configuration, THE RL_Trainer SHALL keep the loss computation and the exported weights in fp32.
23. THE RL_Trainer SHALL default the network size, the training batch size, the Game_Batch width, and the replay window to values that keep peak GPU memory use (training and self-play together) at or below 5 GB on a 6 GB GPU, and SHALL log the peak GPU memory use per iteration.
24. THE RL_Trainer SHALL default the self-play volume per iteration to a value that lets the configured number of iterations complete within the Training_Budget, based on the timed sample in criterion 14.
25. WHEN a continued run is started from a Training_Checkpoint, THE RL_Trainer SHALL count the Training_Budget from the start of that run and SHALL record the cumulative training time in the log and the Model_Manifest.
26. IF a Training_Checkpoint is incomplete, corrupt, or written by an incompatible format version, THEN THE RL_Trainer SHALL exit with a non-zero status and a message that names the problem, and SHALL leave the existing Training_Checkpoint files unchanged.
27. THE RL_Trainer SHALL provide a configurable self-play backend with the values "python-batched" (default) and "node-reference", and WHERE "node-reference" is selected, THE RL_Trainer SHALL generate Training_Samples with Node_Reference_Self_Play on the TypeScript Engine and pass them to the trainer in the sample file format.
28. THE RL_Trainer SHALL record in the per-iteration log the Phase_Times, the number of self-play positions evaluated per second, the mean Game_Batch occupancy (active games divided by batch width), and the fraction of self-play wall-clock time spent in network inference.
29. WHEN the RL_Trainer starts, THE RL_Trainer SHALL print the estimated wall-clock time per iteration of the selected backend from a timed sample, and SHALL print the measured speed ratio between the python-batched backend and the node-reference backend on that sample WHERE the configuration requests a backend comparison.
30. IF the Python_Engine Conformance_Suite fails or the Golden_Vectors do not match the version of the TypeScript Engine and encoder recorded in them, THEN THE RL_Trainer SHALL exit with a non-zero status before the first self-play game and a message that names the failed check, unless the configuration selects the node-reference backend.
31. IF a Game_Batch exceeds the configured GPU memory limit, THEN THE RL_Trainer SHALL exit with a non-zero status and a message that names the Game_Batch width setting.
32. THE Arena SHALL evaluate every exported RL_Bot Model_Artifact on the TypeScript Engine only, regardless of the self-play backend that produced the Model_Artifact.

### Requirement 7: Evolution_Trainer pipeline

**User Story:** As a developer, I want a documented offline pipeline that evolves Evo Bot on 19x19, so that I can regenerate and improve the model without a Python toolchain.

#### Acceptance Criteria

1. THE Evolution_Trainer SHALL live outside the browser bundle, in a dedicated tooling directory of the repository, with its own documented run instructions, and SHALL run in Node and TypeScript.
2. THE Evolution_Trainer SHALL use the Engine for all rule resolution and SHALL play every fitness game on a 19x19 board.
3. THE Evolution_Trainer SHALL maintain a Population of Individuals, each a Weight_Vector of a configurable length between 20 and 50 (default 32) for the Heuristic_Evaluator, with a configurable Population size that defaults to 64.
4. THE Evolution_Trainer SHALL compute the Fitness of each Individual from games that Individual plays in the current generation against other Individuals of the Population (tournament or self-play fitness) and against a configurable number of games per Individual against the Fallback_Player.
5. THE Evolution_Trainer SHALL create each new generation by selecting parents by Fitness, combining the weight vectors of two parents by crossover, and perturbing the result by mutation with a configurable rate and step size.
6. THE Evolution_Trainer SHALL copy a configurable number of the highest-Fitness Individuals unchanged into the next generation.
7. THE Evolution_Trainer SHALL run for a configurable number of generations or until the Training_Budget is used, whichever comes first, with a Training_Budget default of 14,400 seconds of wall-clock time.
8. THE Evolution_Trainer SHALL accept a Seed and use it to initialize every pseudo-random number generator in Population initialization, game pairing, selection, crossover, and mutation.
9. THE Evolution_Trainer SHALL derive the Seed of each fitness game from the Seed, the generation number, and the pairing index, so that the Fitness values do not depend on the number of worker processes.
10. WHEN the Evolution_Trainer runs twice with the same Seed, the same configuration, the same dependency versions, and the same configured number of generations, THE Evolution_Trainer SHALL produce Model_Artifacts with identical Model_Manifest checksums.
11. THE Evolution_Trainer SHALL run fitness games in parallel across a configurable number of Node worker processes on the CPU, and SHALL not require a GPU.
12. IF a fitness game reaches a configurable maximum turn count, THEN THE Evolution_Trainer SHALL score the game with `scoreArea` and assign the result from that score.
13. THE Evolution_Trainer SHALL write the Seed, the configuration, and per-generation statistics (best, mean, and worst Fitness, win rate of the best Individual against the Fallback_Player, wall-clock time) to a log file.
14. THE Evolution_Trainer SHALL write a Training_Checkpoint into the Training_Directory at the end of every generation, containing the full Population with Fitness values, the best Individual, the generation counter, the elapsed training time, the state of every pseudo-random number generator, the configuration, and the format and code version.
15. WHEN the Evolution_Trainer is started with a Training_Checkpoint, THE Evolution_Trainer SHALL resume from the last complete Training_Checkpoint and continue evolving, and, with the same configured number of generations, produce a final Model_Artifact with the same checksum as an uninterrupted run with the same Seed and configuration.
16. WHEN the Training_Budget is used, THE Evolution_Trainer SHALL finish the current generation, write a final Training_Checkpoint, export the Model_Artifact, and exit with status zero.
17. WHEN a continued run is started from a Training_Checkpoint, THE Evolution_Trainer SHALL count the Training_Budget from the start of that run and SHALL record the cumulative generation count in the log and the Model_Manifest.
18. IF a Training_Checkpoint is incomplete, corrupt, or written by an incompatible format version, THEN THE Evolution_Trainer SHALL exit with a non-zero status and a message that names the problem, and SHALL leave the existing Training_Checkpoint files unchanged.
19. WHEN the Evolution_Trainer starts, THE Evolution_Trainer SHALL print the number of fitness games per generation and an estimated wall-clock time per generation computed from a short timed sample of games.
20. THE Evolution_Trainer SHALL export the Individual with the highest Fitness in the final generation as the Model_Artifact of Evo_Bot, as a Float32 Weight_Vector within the Size_Cap of Requirement 9.
21. IF the Evolution_Trainer receives an invalid configuration, THEN THE Evolution_Trainer SHALL exit with a non-zero status and a message that names the invalid field.
22. THE Evolution_Trainer SHALL list every dependency with a pinned version in the repository lockfile.

### Requirement 8: Position encoding and feature extraction (shared)

**User Story:** As a developer, I want the model input to be defined once and shared by the trainers and the browser, so that training and inference agree exactly.

#### Acceptance Criteria

1. THE Game SHALL define the RL_Bot position encoding as a versioned function of an Engine game state, covering at least the own pieces, the enemy pieces, the side to move, the turn number relative to the life activation turn, and the consecutive pass count.
2. THE Game SHALL define the Feature_Extractor as a versioned function of the Engine game state that results from a candidate move, covering at least the own and enemy piece counts, the liberties and group counts, the own and enemy pieces surviving, dying, and born in the next Life generation, and the territory and center proximity of the pieces, with a Feature_Vector length between 20 and 50.
3. THE RL_Trainer and THE Inference_Engine SHALL produce bit-identical encoded values for the same game state (Requirement 21), and THE Evolution_Trainer and THE Inference_Engine SHALL produce the same Feature_Vector for the same game state, using the same shared code.
4. THE Model_Manifest SHALL record the input encoding version for RL_Bot and the feature set version and Weight_Vector length for Evo_Bot.
5. IF the input encoding version or the feature set version in a Model_Manifest differs from the version that the Inference_Engine implements, THEN THE Inference_Engine SHALL reject the Model_Artifact as incompatible.
6. IF the Weight_Vector length in a Model_Manifest differs from the Feature_Vector length of the feature set version, THEN THE Inference_Engine SHALL reject the Model_Artifact as incompatible.

### Requirement 9: Model_Artifact format and loading (shared)

**User Story:** As a player, I want each learned player to load quickly in the browser, so that I can start a game without a long wait.

#### Acceptance Criteria

1. THE Model_Artifact SHALL consist of a binary Float32 weight file and a JSON Model_Manifest, where the weight file of Evo_Bot holds the Weight_Vector only.
2. THE Model_Manifest SHALL record a format version, the model kind ("policy-value" or "heuristic-weights"), the owning player identifier, the Supported_Sizes, the input encoding version (RL_Bot) or the feature set version (Evo_Bot), the shape of each layer (RL_Bot) or the Weight_Vector length (Evo_Bot), the weight file byte length, a SHA-256 checksum of the weight file, the training Seed, the training date, the training iteration or generation reached, the cumulative training time, and the experimental flag.
3. THE Model_Artifact of RL_Bot SHALL not exceed a Size_Cap of 1 MB in total size, and THE Model_Artifact of Evo_Bot SHALL not exceed a Size_Cap of 16 KB in total size.
4. THE Model_Artifact SHALL be served as a static asset of the client build.
5. WHEN the AI_Worker receives the first request for a Learned_Player, THE Inference_Engine SHALL fetch and load the Model_Artifact of that player once and reuse the loaded network for later requests.
6. THE Inference_Engine SHALL evaluate the RL_Bot network with a TypeScript forward pass and the Evo_Bot Heuristic_Evaluator with TypeScript code, and neither SHALL add a new runtime dependency to the client package.
7. WHEN the Inference_Engine loads a Model_Artifact, THE Inference_Engine SHALL verify the weight file byte length and SHA-256 checksum against the Model_Manifest.
8. WHEN the Inference_Engine loads a Model_Artifact, THE Inference_Engine SHALL verify that the Model_Manifest format version is one that the Inference_Engine supports.
9. WHEN the Inference_Engine loads a Model_Artifact, THE Inference_Engine SHALL verify that the model kind and the owning player identifier match the requesting Learned_Player.
10. WHEN the Inference_Engine loads a Model_Artifact, THE Inference_Engine SHALL verify that the total size of the Model_Artifact does not exceed the Size_Cap of the requesting Learned_Player.
11. THE RL_Trainer and THE Evolution_Trainer SHALL export the Model_Artifact in the format that the Inference_Engine loads.
12. THE Inference_Engine SHALL load a Model_Artifact within 2 seconds on the Reference_Machine over a local server.
13. FOR ALL valid Model_Manifest objects, serializing to JSON then parsing SHALL produce an equal object (round-trip property).
14. FOR ALL valid networks and Weight_Vectors, exporting then loading SHALL produce a model that returns outputs equal within 1e-5 to those of the original model on the same input (round-trip property).
15. THE Model_Artifact SHALL contain only the data needed for inference, and THE Training_Checkpoint SHALL be stored in the Training_Directory, outside `packages/client/public` and outside the client build, so that the Size_Cap does not apply to the Training_Checkpoint.
16. WHEN the client is built, THE build output SHALL contain no file of a Training_Checkpoint.

### Requirement 10: Missing or failed model, safe fallback (shared)

**User Story:** As a player, I want the game to keep working when a model cannot be used, so that I never get stuck on a computer turn.

#### Acceptance Criteria

1. IF the fetch of a Model_Artifact fails, THEN THE Learned_Player SHALL play the move that the Fallback_Player chooses for the same state and seed.
2. IF a Model_Artifact fails the byte length, checksum, format version, model kind, owner, Size_Cap, encoding version, feature set version, or Weight_Vector length check, THEN THE Learned_Player SHALL play the move that the Fallback_Player chooses for the same state and seed.
3. IF a Model_Artifact cannot be parsed, THEN THE Learned_Player SHALL play the move that the Fallback_Player chooses for the same state and seed.
4. WHEN a Learned_Player uses the Fallback_Player, THE AI_Worker SHALL report the reason to the client, and THE Game SHALL show a notice that names that Learned_Player and states that a fallback move was used.
5. WHEN a Model_Artifact load fails, THE Inference_Engine SHALL retry the load no more than once per page session for that Learned_Player and SHALL cache the failure.
6. THE Learned_Player SHALL return a Legal_Action in every fallback case.
7. WHEN the load of the Model_Artifact of one Learned_Player fails, THE Inference_Engine SHALL leave the loaded state of the other Learned_Player unchanged.

### Requirement 11: Board size handling

**User Story:** As a player, I want the learned players to behave sensibly on every board size, so that the game works even where no model was trained.

#### Acceptance Criteria

1. THE Model_Manifest of each shipped Model_Artifact SHALL list the Supported_Sizes, and THE shipped Model_Artifacts SHALL list the size 19.
2. WHEN a move is requested for a board size that is a Supported_Size, THE Learned_Player SHALL choose the move with its network.
3. WHEN a move is requested for a board size that is not a Supported_Size, THE Learned_Player SHALL play the move that the Fallback_Player chooses for the same state and seed.
4. WHEN a Learned_Player uses the Fallback_Player because the board size is unsupported, THE Game SHALL show a notice that names that Learned_Player, the unsupported size, and the Fallback_Player.
5. WHERE a Learned_Player is selected on the Setup_Screen and the chosen board size is not a Supported_Size, THE Setup_Screen SHALL show the notice "plays on 19x19 only, uses Do Better Bob moves on this board" next to the choice, with the Learned_Player name.
6. THE Game SHALL leave the default board size selection of the Setup_Screen unchanged when a Learned_Player is selected.

### Requirement 12: Legal move handling (shared)

**User Story:** As a player, I want the learned players to never make an illegal move, so that games never stall or crash.

#### Acceptance Criteria

1. WHEN a Learned_Player chooses a move with its network, THE Learned_Player SHALL restrict the choice to a pass and the placements that the Engine reports from `legalMoves`.
2. THE Learned_Player SHALL return an action that `applyAction` accepts for the current state.
3. THE Learned_Player SHALL return a pass or a placement and SHALL return a resign action in no case.
4. IF the network score (RL_Bot) or the Heuristic_Evaluator score (Evo_Bot) is non-finite for every Legal_Action, THEN THE Learned_Player SHALL play the move that the Fallback_Player chooses for the same state and seed.
5. IF the game status is not "playing", THEN THE Learned_Player SHALL return a pass.
6. THE Learned_Player SHALL leave the current Game state unmodified during move selection.
7. THE RL_Trainer and THE Evolution_Trainer SHALL apply the same legal-move restriction as the Learned_Player during games, so that only Legal_Actions are played and recorded.

### Requirement 13: Deterministic inference (shared)

**User Story:** As a developer, I want each learned player to choose the same move for the same state and seed, so that games and tests are reproducible.

#### Acceptance Criteria

1. WHEN the same game state, Seed, and Model_Artifact are supplied, THE Learned_Player SHALL return the same action on every call.
2. THE Learned_Player SHALL use only the Seed from the AI_Request as its source of randomness, and SHALL not read the clock or `Math.random`.
3. WHEN several Legal_Actions share the highest score, THE Learned_Player SHALL choose among them using the random source created from the Seed.
4. WHERE the AI_Request does not supply a Seed, THE AI_Worker SHALL create one in the same way as for the other Computer_Players.

### Requirement 14: Network architecture and inference latency

**User Story:** As a player, I want the learned players to move quickly on 19x19, so that the game stays responsive.

#### Acceptance Criteria

1. THE Policy_Value_Network SHALL be a Convolutional_Network, and THE Model_Manifest of RL_Bot SHALL describe each layer by its kind, kernel size, and channel counts.
2. THE Policy_Value_Network SHALL have at most 4 residual blocks and at most 32 channels in every layer, and THE Heuristic_Evaluator SHALL have a Weight_Vector of 20 to 50 weights.
3. THE Inference_Engine SHALL evaluate the RL_Bot network on a 19x19 position with a single forward pass, and SHALL choose the Evo_Bot move with the One_Ply_Search over the Legal_Actions without a deeper search.
4. THE Inference_Engine SHALL run in the AI_Worker and SHALL not run on the main thread.
5. THE Arena SHALL include a latency benchmark that measures the median and the 95th-percentile move time of each Learned_Player on 19x19 positions drawn from the start, middle, and late game, with the model loaded, in the AI_Worker environment or an equivalent Node environment, and SHALL record the Reference_Machine.
6. THE Latency_Budget SHALL default to 100 ms and SHALL be a configuration constant that the benchmark reads.
7. WHEN the measured 95th-percentile move time of a Learned_Player on 19x19 exceeds the Latency_Budget, THE benchmark SHALL report the Learned_Player as over budget.
8. IF a Learned_Player is reported over budget, THEN THE evaluation report SHALL record the measurement, and THE Learned_Player SHALL be shipped as "experimental" under Requirement 16 unless a smaller or cheaper model meets the Latency_Budget or a new Latency_Budget value of at most 300 ms is recorded in the evaluation report together with the measurement.
9. WHEN a Learned_Player receives its first move request, THE Learned_Player SHALL return an action within 2500 ms plus the Latency_Budget, including the Model_Artifact load.
10. WHEN a move request carries a time budget, THE Learned_Player SHALL return an action within that budget when the model is loaded and the budget is not shorter than the measured 95th-percentile move time.

### Requirement 15: Evaluation against existing players

**User Story:** As a developer, I want a repeatable measurement of each learned player's strength on 19x19, so that I can decide whether a trained model is good enough to ship.

#### Acceptance Criteria

1. THE Arena SHALL play each Learned_Player against the UCT_MCTS_Player, Bob, and Proliferator, each as a separate matchup, using the Engine rules on a 19x19 board.
2. THE Arena SHALL play RL_Bot against Evo_Bot as a separate matchup.
3. THE Arena SHALL alternate the colors of the Learned_Player between games and use a configurable game count per matchup, board size, maximum turn count, and Seed.
4. THE Arena SHALL use the default game counts of 100 for matchups against Bob, Proliferator, and the other Learned_Player, and 50 for matchups against the UCT_MCTS_Player at 3000 ms.
5. THE Arena SHALL report for each matchup the game count, the wins, losses, draws, win rate of the Learned_Player, and a 95% confidence interval for the win rate.
6. THE Arena SHALL run games in parallel across a configurable number of worker processes, and SHALL print an estimated wall-clock time for the run before the first game starts.
7. THE Arena SHALL record in the report the wall-clock time of each matchup.
8. WHEN the Arena runs twice with the same Seed, game count, configuration, and Model_Artifact, THE Arena SHALL report the same results for matchups that do not depend on a wall-clock time budget.
9. THE Arena SHALL run the UCT_MCTS_Player with the default time budget of 3000 ms unless a budget is configured.
10. WHERE a shorter UCT_MCTS_Player time budget is configured, THE Arena SHALL record that budget in the report next to the matchup.
11. IF a game exceeds the maximum turn count, THEN THE Arena SHALL score that game with `scoreArea`.
12. THE Arena SHALL write the evaluation report to a file that is committed together with the Model_Artifact, and SHALL record the Model_Manifest checksum, the Reference_Machine, and the latency benchmark result in that report.

### Requirement 16: Shipping at the end of the budget, experimental label, and resumable training

**User Story:** As a maintainer, I want the model that results at the end of the training budget to ship with an honest label and to be resumable, so that the player is available immediately and can be improved later.

#### Acceptance Criteria

1. THE evaluation report SHALL state for each matchup whether the win rate of the Learned_Player reaches the Minimum_Bar and whether the win rate reaches the Target_Bar.
2. WHEN every matchup of a Learned_Player against the UCT_MCTS_Player, Bob, and Proliferator reaches the Minimum_Bar and the latency benchmark is within the Latency_Budget, THE Model_Manifest of that Learned_Player SHALL set the experimental flag to false.
3. IF any Minimum_Bar is missed or the latency benchmark exceeds the Latency_Budget, THEN THE Model_Manifest of that Learned_Player SHALL set the experimental flag to true, and THE evaluation report SHALL list the missed matchups with their results and confidence intervals.
4. WHEN the Training_Budget of a trainer is used, THE trainer SHALL export the resulting Model_Artifact for shipping regardless of whether the Minimum_Bar is reached.
5. WHILE the loaded Model_Manifest of a Learned_Player has the experimental flag set to true, THE Game SHALL show the text "experimental" next to the name of that Learned_Player on the Setup_Screen and in the Computer_Label.
6. WHEN a Learned_Player has no shipped Model_Artifact, THE Game SHALL still list that Learned_Player, and THE Learned_Player SHALL use the Fallback_Player with the notice in Requirement 10.
7. WHEN a trainer exports a Model_Artifact, THE trainer SHALL write the Model_Manifest experimental flag from the evaluation result of Criteria 2 and 3, and SHALL set the flag to true when no evaluation report exists yet.
8. THE Training_Checkpoint of each Learned_Player SHALL contain all state needed to continue training later: for RL_Bot the network weights, the optimizer state, the replay and self-play state, the random number generator states, the iteration counter, the configuration, and the format and code version; for Evo_Bot the full Population, the random number generator states, the generation counter, the configuration, and the format and code version.
9. WHEN training is started from a Training_Checkpoint, THE trainer SHALL continue from the iteration or generation recorded in that Training_Checkpoint, and SHALL export a new Model_Artifact whose Model_Manifest records the cumulative iteration or generation count.
10. THE shipped Model_Artifact SHALL remain separate from the Training_Checkpoint, and THE Training_Checkpoint SHALL be stored in the Training_Directory without the Size_Cap.

### Requirement 17: Automated tests

**User Story:** As a developer, I want automated tests for both learned players, so that regressions in registration, inference, fallback, and training are caught.

#### Acceptance Criteria

1. THE client test suite SHALL verify that each Learned_Player returns only actions that the Engine accepts, for all generated legal game states on a Supported_Size, using a small fixture Model_Artifact for each model kind.
2. THE client test suite SHALL verify that each Learned_Player returns the same action on repeated calls with the same state, Seed, and Model_Artifact.
3. FOR ALL values of the player identifier, THE Game SHALL resolve each valid identifier to itself and every other value to the UCT_MCTS_Player.
4. THE client test suite SHALL verify each fallback case in Requirement 10 and the unsupported size case in Requirement 11 for each Learned_Player, including that the returned action is a Legal_Action.
5. THE client test suite SHALL verify the Model_Manifest round trip and the export-then-load round trip from Requirement 9 for each model kind.
6. THE client test suite SHALL verify that the Inference_Engine rejects a Model_Artifact with a wrong checksum, a wrong byte length, an unsupported format version, an unsupported encoding or feature set version, a wrong Weight_Vector length, a wrong model kind, a wrong owner, and a size above the Size_Cap.
7. THE client test suite SHALL verify that the position encoding and the Feature_Vector of a fixed set of game states equal expected values stored in the Golden_Vectors that the Python encoder tests (Requirement 21) and the Evolution_Trainer tests also check.
8. THE client test suite SHALL cover the display names, selector options, order of the Computer_Players, the experimental label, Saved_Game round trip, and worker dispatch for each Learned_Player.
9. THE RL_Trainer SHALL include a smoke test that runs one tiny Batched_Self_Play and training iteration on a small configuration with a fixed Seed on the CPU and produces a loadable Model_Artifact, a test that the node-reference backend produces a loadable Model_Artifact on the same configuration, a test that Batched_Self_Play gives equal samples on two runs with the same Seed in CPU mode, a test that a tiny run stops at a short Training_Budget with a final Training_Checkpoint and a loadable Model_Artifact, and a test that a resumed run continues from the Training_Checkpoint iteration counter.
10. THE Evolution_Trainer SHALL include tests that verify, on a small configuration with a fixed Seed, that the same Seed gives the same final Model_Artifact checksum, that the Fitness values do not depend on the worker count, that a resumed run matches an uninterrupted run, that a short Training_Budget stops the run with a final Training_Checkpoint, and that the exported artifact is loadable.
11. THE client test suite SHALL verify that the Feature_Extractor returns a Feature_Vector of the configured length with finite values for all generated legal game states, and that the One_Ply_Search returns the legal move with the highest Heuristic_Evaluator score, with ties broken by the Seed, for a fixture Weight_Vector.
12. THE client test suite SHALL verify the experimental label for a manifest with the flag set to true and the absence of the label for a manifest with the flag set to false.
13. THE client test suite SHALL verify that the client build output contains the Model_Artifacts and no Training_Checkpoint file.
14. FOR ALL parent weight vectors of equal length, THE Evolution_Trainer crossover SHALL produce a child whose every weight equals the weight of one of the two parents at the same position, and the mutation SHALL keep the vector length unchanged.
15. FOR ALL Populations and Fitness values, THE Evolution_Trainer selection SHALL return a next generation with the configured Population size, containing the configured number of unchanged elite Individuals.
16. THE Arena tests SHALL verify the confidence interval computation, the color alternation, and the bar evaluation of Requirement 16 on fixed example results.
17. THE test suite SHALL run the Conformance_Suite of Requirements 19 and 21 as part of the standard test commands and in CI, and a failing conformance test SHALL fail the build.
18. THE Python_Engine tests SHALL run on the CPU without a GPU, and SHALL run the same tests on the GPU WHERE a CUDA GPU is available, with identical expected results.

### Requirement 18: Python_Engine port of the Engine rules

**User Story:** As a developer, I want a Python port of the Engine rules that plays many games at once as tensors, so that RL Bot self-play runs on the GPU instead of being limited by Node on the CPU.

#### Acceptance Criteria

1. THE Python_Engine SHALL implement the Engine rules for the 9x9, 13x13 and 19x19 board sizes: the turn order, stone placement, Go capture of enemy groups with no liberties, the suicide rule, the positional superko repetition rule of the Engine, Life generation, the life activation turn, passes, the end of the game by consecutive passes, and the legal placements.
2. THE Python_Engine SHALL implement the area scoring and the game result of the Engine `scoreArea` function, including komi and the assignment of regions that border both teams or no stones.
3. THE Python_Engine SHALL represent a Game_Batch as numpy or torch tensors, and SHALL advance all active games of the Game_Batch with one call that takes one action per game.
4. THE Python_Engine SHALL compute for each game of a Game_Batch the set of legal placements as a boolean tensor, equal to the set that the Engine `legalMoves` returns for the same state.
5. WHEN an action is not accepted by the Engine rules for a game, THE Python_Engine SHALL reject it for that game with the same reject reason as the Engine, and SHALL leave the state of that game unchanged.
6. THE Python_Engine SHALL execute on the CPU or on the selected CUDA device with the same results for the same inputs, because the rule computations use integer and boolean arithmetic only.
7. THE Python_Engine SHALL record, for each applied action, the data that the encoding needs: the board before and after Go captures, the points born and died in the Life generation, and the captured points.
8. WHEN a game of a Game_Batch ends, THE Python_Engine SHALL mark that game finished with its result and SHALL exclude it from further actions without changing the other games.
9. THE Python_Engine SHALL contain no pseudo-random number generation in the rules, so that every rule result is a deterministic function of the state and the action.
10. THE Python_Engine SHALL document, in the run instructions, each place where its rules are implemented differently from the Engine for speed, and each of these implementations SHALL be covered by the Conformance_Suite.
11. THE TypeScript Engine SHALL remain the single source of truth for the Game rules, for the Arena, and for the shipped game, and the Python_Engine SHALL be used only by the RL_Trainer and its tests.

### Requirement 19: Python_Engine conformance to the TypeScript Engine

**User Story:** As a maintainer, I want proof that the Python_Engine matches the TypeScript Engine exactly, so that the network trains on the real game and not on a subtly different one.

#### Acceptance Criteria

1. THE Python_Engine SHALL produce, for every position and action in the Golden_Vectors, the same accepted or rejected outcome, the same reject reason, the same resulting board, the same player to move, the same turn number, the same consecutive pass count, and the same game status and result as the TypeScript Engine.
2. THE Python_Engine SHALL produce, for every position in the Golden_Vectors, the same set of legal placements as the TypeScript Engine `legalMoves`.
3. THE Python_Engine SHALL produce, for every finished position in the Golden_Vectors, the same area score, the same territory assignment and the same winner as the TypeScript Engine `scoreArea`.
4. THE repository SHALL contain a script that generates the Golden_Vectors by running the TypeScript Engine, and the Golden_Vectors SHALL record the Engine and encoder version and the generation seed.
5. THE Golden_Vectors SHALL include targeted cases for single-stone and multi-stone captures, capture of the player's own group by suicide, captures that open liberties, superko rejections, a placement whose capture and Life generation interact, Life births and deaths on the border and in the corners, the life activation turn boundary (the turn before, at and after), consecutive passes, resignation handling, scoring with neutral regions, and each supported board size.
6. THE Golden_Vectors SHALL include complete games, generated from a fixed Seed with random legal play and with mixed random and Bob play, that record every action, every resulting state and the final result, and SHALL include games that reach the maximum turn count.
7. THE Conformance_Suite SHALL include a Differential_Test that, for a configurable number of seeded random games on each board size, applies the same action sequence to the Engine and to the Python_Engine and compares every resulting state, legal move set and outcome, and SHALL print the seed and the first diverging step when it finds a difference.
8. THE Conformance_Suite SHALL run the Golden_Vectors checks on every run of the Python test command and SHALL run a larger Differential_Test configuration in CI.
9. IF the Golden_Vectors were generated by a different version of the TypeScript Engine than the checked-out Engine, THEN THE Conformance_Suite SHALL fail with a message that asks for regeneration.
10. IF any conformance check fails, THEN THE RL_Trainer SHALL not start Batched_Self_Play (Requirement 6, criterion 30).
11. FOR ALL reachable positions and legal actions, applying the action in the Python_Engine and in the TypeScript Engine SHALL give equal resulting states (equivalence property).
12. FOR ALL reachable positions, THE set of actions that the Python_Engine accepts SHALL equal the set of actions that the TypeScript Engine accepts (legal move equivalence property).

### Requirement 20: Batched GPU self-play

**User Story:** As a developer, I want many self-play games to run in parallel with batched network inference on the GPU, so that the 4-hour budget produces far more training data than Node self-play.

#### Acceptance Criteria

1. THE Self_Play_Generator SHALL, at every ply, encode the current position of every active game of the Game_Batch, evaluate the Policy_Value_Network once for all of them on the selected device, and sample one action per game from the masked policy.
2. THE Self_Play_Generator SHALL mask the policy of each game with the legal placements of the Python_Engine and the pass rule of the shipped player (pass allowed from the configured minimum turn, or when no placement is legal), so that only Legal_Actions are played and recorded.
3. THE Self_Play_Generator SHALL sample each game's moves from a per-game pseudo-random stream derived from the Seed, the iteration and the game index, so that the stream of one game does not depend on the other games of the Game_Batch.
4. THE Self_Play_Generator SHALL replace finished games of a Game_Batch with new games, or run each Game_Batch until all games finish, as configured, and SHALL record the Game_Batch occupancy.
5. IF a game reaches the configured maximum turn count, THEN THE Self_Play_Generator SHALL score the game with the Python_Engine area score and assign the Reward from that score.
6. THE Self_Play_Generator SHALL record the Training_Samples of all games in the Game_Batch in an in-memory replay buffer without writing intermediate sample files.
7. THE Self_Play_Generator SHALL keep the GPU memory use of the Game_Batch below the limit of Requirement 6 criterion 23, using a default Game_Batch width that is chosen for 6 GB of VRAM.
8. WHEN the same Seed, configuration, dependency versions, Game_Batch width and network weights are used in CPU mode, THE Self_Play_Generator SHALL produce equal Training_Samples.
9. THE Self_Play_Generator SHALL support the sampling temperature schedule and the pass rule of the node-reference backend with the same configuration fields.
10. WHERE the node-reference backend and the python-batched backend are given the same game from the same recorded action sequence, THE two backends SHALL record equal encoded positions, flags and Rewards for that sequence.

### Requirement 21: Encoder bit-compatibility and golden vectors for the encoding

**User Story:** As a developer, I want the Python encoding to match the `@go-life/learned` encoding bit for bit, so that a network trained on Python self-play positions sees exactly what the browser feeds it.

#### Acceptance Criteria

1. THE Python encoder SHALL produce, for every game state in the Golden_Vectors, the same packed bit planes, the same scalar planes and the same expanded input tensor as the `@go-life/learned` function `encodePacked` followed by `expandPacked`, bit for bit.
2. THE Golden_Vectors for the encoder SHALL be generated by the same script as the Engine Golden_Vectors, SHALL record the encoding version and the plane layout, and SHALL cover all board sizes, early, middle and late game states, states before, at and after the life activation turn, states with each consecutive pass count, and states with Black and with White to move.
3. WHEN the encoding version in the Golden_Vectors differs from the encoding version of the Python encoder, THEN THE Conformance_Suite SHALL fail with a message that names both versions.
4. THE Python encoder SHALL compute the planes that depend on one Life generation (own and enemy stones after one generation) from the Python_Engine Life generation, and the Conformance_Suite SHALL check them against the Golden_Vectors.
5. THE RL_Trainer SHALL use the Python encoder for Batched_Self_Play and for training, and SHALL use the same encoding version in the Model_Manifest of the exported Model_Artifact as the `@go-life/learned` loader requires.
6. THE Python exporter SHALL write Model_Artifacts whose bytes equal those that the shared TypeScript exporter writes for the same network and metadata (cross-language artifact fixture), and the exported network SHALL load through the TypeScript loader and give outputs equal within 1e-5 to the PyTorch outputs on the Golden_Vectors positions.
7. FOR ALL game states in the Golden_Vectors and for generated states from the Differential_Test, THE Python encoder output SHALL equal the TypeScript encoder output (encoder equivalence property).

### Requirement 22: Seeded openings for RL self-play

**User Story:** As a developer, I want a share of RL self-play games to start from positions taken partway through Proliferator games, so that an untrained network produces structured, informative training data instead of games that end at ply 17.

#### Acceptance Criteria

1. THE Opening_Generator SHALL live in `tools/training` as Node and TypeScript code, SHALL play its games on the TypeScript Engine with the Proliferator and Bob agents, and SHALL derive the seed of every game with `deriveSeed` from the library seed and the game index.
2. WHEN the Opening_Generator runs twice with the same library seed, the same configuration and the same `engineVersion`, THE Opening_Generator SHALL write byte-identical Opening_Library files.
3. THE Opening_Generator SHALL store every Opening_Position as the list of accepted actions from `newGame` to that position, together with the side to move and the ply count.
4. THE Opening_Generator SHALL draw the stored ply of each Opening_Position from a configurable range of plies, with a default range of 20 to 120.
5. THE Opening_Generator SHALL read the Life activation turn from the Engine `DEFAULT_CONFIG` and SHALL draw a configurable fraction of the plies, with a default of 0.5, from plies after that activation turn, WHERE the configured range contains such plies.
6. THE Opening_Generator SHALL use Proliferator-versus-Proliferator games for every Opening_Position by default, and WHERE a Bob mix share greater than 0 is configured, THE Opening_Generator SHALL play that share of the games as Bob-versus-Proliferator games with the colors assigned by the game seed.
7. THE Opening_Generator SHALL write a configurable number of Opening_Positions per side to move, with a default of 2000 for Black to move and 2000 for White to move.
8. IF a generated game ends before the drawn ply, THEN THE Opening_Generator SHALL discard that game and SHALL replace it with the next game that the same derived seed sequence yields, so that every stored Opening_Position has a game that is still in progress.
9. THE Opening_Library SHALL record a library format version, the `engineVersion` hash of the TypeScript Engine, the library seed, the configuration, the board size, the agent mix, the ply range, the count of Opening_Positions per side to move, and the SHA-256 of the stored positions.
10. IF the Opening_Library file is missing, unreadable, malformed, or fails the SHA-256 check, THEN THE RL_Trainer SHALL exit with a non-zero status before the first self-play game and a message that names the file and the problem.
11. IF the `engineVersion` or the library format version in the Opening_Library differs from the version in the Golden_Vectors, THEN THE RL_Trainer SHALL refuse to start with a non-zero status and a message that names the file, both versions and the command that regenerates the Opening_Library.
12. THE Opening_Loader SHALL rebuild the full Game_Batch state of every Opening_Position by replaying its move list through the Python_Engine, including the board, the player to move, the turn number, the consecutive pass count, the status and the superko hash history.
13. IF the Python_Engine rejects an action while it replays a move list, THEN THE Opening_Loader SHALL exit with a non-zero status and a message that names the file, the position index and the ply of the rejected action.
14. FOR ALL Opening_Positions in the Golden_Vectors, THE Python_Engine state after the replay SHALL equal the TypeScript Engine state after the same replay in the board, the player to move, the turn number, the consecutive pass count, the status, the superko hash history and the legal move set (opening replay equivalence property).
15. THE Golden_Vectors SHALL include an opening file that the same generator script writes from a small seeded Opening_Library, that covers board sizes 9 and 19, positions before, at and after the Life activation turn, Black and White to move, and positions that follow a pass.
16. THE RL_Trainer SHALL accept an `openings` configuration section with the fields: library path, `openingShare` (start value), schedule type ("linear" or "step"), `openingShareFloor`, `decayIterations` (linear schedule), `stepIteration` (step schedule), ply range, and `shortGamePlies`, and SHALL load default values from `config.default.json`.
17. IF an `openings` field is invalid, including an `openingShare` or `openingShareFloor` outside 0 to 1, a floor above the start value, a ply range with a minimum above its maximum, or a maximum ply not below `maxTurns`, THEN THE RL_Trainer SHALL exit with a non-zero status and a message that names the invalid field.
18. THE RL_Trainer SHALL compute the Opening_Share of iteration `i` as `max(openingShareFloor, openingShare * (1 - i / decayIterations))` for the linear schedule, and as `openingShare` for iterations below `stepIteration` and `openingShareFloor` from `stepIteration` on for the step schedule.
19. THE Self_Play_Generator SHALL decide for each game whether it starts from an Opening_Position by one draw of a Mulberry32 stream keyed by `deriveSeed(Seed, iteration, game index, opening stream tag)`, and SHALL select the Opening_Position by a second draw of the same stream, so that the choice of a game does not depend on the other games of the Game_Batch.
20. THE Self_Play_Generator SHALL use the opening stream of criterion 19 only, so that the move sampling streams of Requirement 20 criterion 3 are not consumed by the opening choice.
21. THE Self_Play_Generator SHALL start games of one Game_Batch from different Opening_Positions and from the empty board at the same time, in both the refill and the drain mode.
22. THE Self_Play_Generator SHALL record Training_Samples only for Network_Plies, and SHALL record no Training_Sample for a ply that belongs to an Opening_Position.
23. THE Self_Play_Generator SHALL assign the Reward of every recorded Training_Sample from the final result of the game as in Requirement 6 criterion 4, and SHALL score a game that reaches `maxTurns` with `scoreArea`, counting the plies of the Opening_Position in the turn number.
24. THE Self_Play_Generator SHALL count the sampling temperature schedule in Network_Plies and SHALL apply the pass rule and the `maxTurns` limit to the Engine turn number, which includes the plies of the Opening_Position.
25. WHERE the Opening_Share of an iteration is 0 or the `openings` section is disabled, THE Self_Play_Generator SHALL produce Training_Samples that are equal to those of a run without the `openings` section for the same Seed, configuration and network weights, and THE RL_Trainer SHALL NOT read the Opening_Library.
26. WHERE the node-reference backend is selected, THE Self_Play_Generator SHALL support the same opening choice and the same sample semantics, and THE two backends SHALL record equal encoded positions, flags and Rewards for the same Opening_Position and the same recorded action sequence.
27. WHEN the same Seed, configuration, dependency versions, Game_Batch width, network weights and Opening_Library are used in CPU mode, THE Self_Play_Generator SHALL produce equal Training_Samples.
28. THE RL_Trainer SHALL record the SHA-256 of the Opening_Library and the `openings` configuration in every Training_Checkpoint.
29. IF a Training_Checkpoint is resumed with an Opening_Library whose SHA-256 differs from the recorded one, THEN THE RL_Trainer SHALL exit with a non-zero status and a message that names both files and the mismatch, and SHALL leave the Training_Checkpoint files unchanged.
30. WHEN a run resumes from a Training_Checkpoint in CPU mode with the same configured number of iterations, THE RL_Trainer SHALL produce the same final Model_Artifact checksum as an uninterrupted run, with the Opening_Share computed from the absolute iteration counter.
31. THE RL_Trainer SHALL write, in every per-iteration log line, the Opening_Share, the number of games that started from an Opening_Position, the mean game length in plies including the Opening_Position plies, the mean number of Network_Plies per game, and the fraction of games shorter than `shortGamePlies` plies, with a default of 30.
32. IF the fraction of games shorter than `shortGamePlies` in an iteration is at least 0.5, THEN THE RL_Trainer SHALL write a warning line that states the fraction and the Opening_Share.
33. THE RL_Trainer SHALL leave Evo_Bot, the Evolution_Trainer, the Arena, the Model_Artifact format and the shipped game unchanged by this requirement.
34. THE README of `tools/training` SHALL document how to generate the Opening_Library, the default values, the rationale for seeded openings, and the measured numbers of the Introduction (about 17 plies for untrained self-play from the empty board, about 241 plies and about 40 stones for Proliferator-versus-Proliferator games).

### Requirement 23: Bounded policy loss for RL self-play training

**User Story:** As a developer, I want the policy term of the RL_Trainer loss to be bounded, so that large color-signed advantages cannot drive the policy entropy to zero within a few iterations.

#### Acceptance Criteria

1. THE RL_Trainer SHALL accept the boolean configuration field `training.normalizeAdvantages` with the default true.
2. WHERE `training.normalizeAdvantages` is true, THE RL_Trainer SHALL replace the Advantage of every Valid_Policy_Record of a training batch by the Normalized_Advantage, computed as the Advantage minus the mean of the Advantages of the batch, divided by the population standard deviation of those Advantages plus 1e-8.
3. THE RL_Trainer SHALL compute the mean and the standard deviation of criterion 2 over the Valid_Policy_Records of the batch only, and SHALL treat the Advantage as a constant, so that no gradient flows through the normalization or through the value head via the policy term.
4. THE RL_Trainer SHALL accept the numeric configuration field `training.logpFloor` with the default `log(0.001)` (about -6.9), at most 0, where negative infinity disables the floor.
5. WHEN a Valid_Policy_Record has a negative advantage (normalized when `training.normalizeAdvantages` is true) and a log-probability below the Logp_Floor, THE RL_Trainer SHALL give that record, a Floor_Cut_Record, a policy term of zero gradient, with the log-probability replaced by the Logp_Floor in the value of the term.
6. THE Policy_Loss of any batch SHALL be at least the negative product of the largest absolute advantage of its Valid_Policy_Records (normalized when `training.normalizeAdvantages` is true) and the absolute value of the Logp_Floor, WHERE the Logp_Floor is finite (lower bound property).
7. WHERE `training.normalizeAdvantages` is false and `training.logpFloor` is negative infinity, THE RL_Trainer SHALL compute the Policy_Loss, the value term, the entropy term and the total loss exactly as the formula that existed before this requirement, `mean(-(z - v.detach()) * logp)` over the Valid_Policy_Records (regression property).
8. THE RL_Trainer SHALL leave the value term, the entropy term, the masking of occupied points and of the pass, and the temperature handling of the loss unchanged by this requirement.
9. THE RL_Trainer SHALL use these defaults in `config.default.json`: `training.replayRatio` 1, `training.learningRate` 3e-4, `training.replayWindow` 20000, `openings.openingShare` 0.9, `openings.openingShareFloor` 0.5, `openings.decayIterations` 200, `iterations` 1000, and `training.entropyWarn` 0.5, so that the training budget is the stopping rule of a default run.
10. IF `training.normalizeAdvantages` is not a boolean, `training.logpFloor` is not a number or is above 0, or `training.entropyWarn` is not a number or is below 0, THEN THE RL_Trainer SHALL exit with a non-zero status and a message that names the invalid field by its dotted name.
11. THE RL_Trainer SHALL write, in every per-iteration log line, the mean and the standard deviation of the Advantage before normalization (`advMean`, `advStd`), the fraction of Valid_Policy_Records that were Floor_Cut_Records (`policyCutFraction`), and the mean policy entropy (`entropy`).
12. IF the mean policy entropy of an iteration is below `training.entropyWarn`, THEN THE RL_Trainer SHALL write a warning line that states the entropy, the threshold and the iteration.
13. WHEN a run resumes from a Training_Checkpoint, THE RL_Trainer SHALL compare `training.normalizeAdvantages` and `training.logpFloor`, together with the fields that it already compares, and IF any differs from the recorded value, including a Training_Checkpoint that has no record of these fields, THEN THE RL_Trainer SHALL exit with a non-zero status, a message that names the field, the current value and the recorded value, and SHALL leave the Training_Checkpoint files unchanged.
14. THE RL_Trainer SHALL allow `training.entropyWarn` to differ between the writing run and the resuming run, because it changes only a log line.
15. THE RL_Trainer SHALL leave Evo_Bot, the Evolution_Trainer, the Arena, the Model_Artifact format and the shipped game unchanged by this requirement.
16. WHEN the entropy of the policy is measured after repeated training steps on a synthetic batch in which every Valid_Policy_Record has a negative Reward, THE RL_Trainer SHALL keep the mean policy entropy above a stated threshold (synthetic training test).
17. WHEN a 10-minute CUDA diagnostic run uses the default configuration, THE acceptance check SHALL report the mean entropy after 5 iterations, the range of `policyLoss`, and the largest `policyCutFraction`, and the check passes WHEN the entropy is at least 1.0 and `policyLoss` stays at or above the bound of criterion 6 (the check reports numbers, and training to the strength bars of open question 9 is not guaranteed).
18. THE README of `tools/training` SHALL describe the change, the measured numbers of the Introduction, how to read `advMean`, `advStd`, `policyCutFraction`, `entropy` and the entropy warning, and that a previous `rl-bot` checkpoint cannot be resumed under the new loss, so that a new run needs a new checkpoint directory.

### Requirement 24: Lookahead RL Bot move choice (afterstate value player)

**User Story:** As a player, I want RL Bot to choose moves by looking one move ahead with the Engine and a small value network, so that the Engine handles captures and Life and the network only has to judge positions.

#### Acceptance Criteria

1. WHERE the Model_Manifest of RL_Bot has the model kind "afterstate-value", WHEN a move is requested on a Supported_Size, THE Lookahead_Chooser SHALL build the Candidate_Set with the Evo_Bot candidate generator, using the search radius and `maxCandidates` of the Model_Manifest.
2. THE Lookahead_Chooser SHALL include a pass in the Candidate_Set only WHEN the RL_Bot pass rule allows it (the turn number is at least `passMinTurn` of the Model_Manifest, or no placement of the Candidate_Set is legal).
3. THE Lookahead_Chooser SHALL apply each candidate to the current state with the Engine `applyAction` and SHALL drop each candidate that the Engine rejects.
4. WHEN a candidate ends the game, THE Lookahead_Chooser SHALL score the candidate with WIN_SCORE, LOSS_SCORE or DRAW_SCORE from the viewpoint of the player who made the move, as Evo_Bot does.
5. WHEN a candidate does not end the game, THE Lookahead_Chooser SHALL score the candidate as the negated Afterstate_Value_Network output for the `enc-v1` encoding of the Afterstate (Value_Perspective).
6. THE Lookahead_Chooser SHALL play the candidate with the highest score and SHALL break ties among equal highest scores with the random source created from the Seed.
7. IF the Afterstate_Value_Network output is non-finite for a candidate, THEN THE Lookahead_Chooser SHALL exclude that candidate from the choice.
8. IF no candidate has a finite score, THEN THE Lookahead_Chooser SHALL play the move that the Fallback_Player chooses for the same state and seed.
9. IF the Candidate_Set has no legal candidate, THEN THE Lookahead_Chooser SHALL return a pass.
10. THE Lookahead_Chooser SHALL return an action that `applyAction` accepts, SHALL leave the current Game state unmodified, and SHALL use only the Seed as its source of randomness.
11. THE Afterstate_Value_Network SHALL be a Convolutional_Network with a stem, at most 4 residual blocks of at most 32 channels, and a value head, SHALL have no policy head, and SHALL default to 2 residual blocks of 16 channels, reusing the layer kinds and the `enc-v1` encoding of the Policy_Value_Network.
12. THE Afterstate_Value_Network SHALL end in a tanh, so that every output lies in [-1, 1].
13. THE Lookahead_Chooser SHALL default `maxCandidates` to 32 for play and the search radius to 2.
14. WHERE evaluating the candidates of one position in one batched call is faster on the Reference_Machine than evaluating them one by one, THE Lookahead_Chooser SHALL evaluate them in one batched call, and the batched outputs SHALL equal the one-by-one outputs.
15. THE latency benchmark of Requirement 14 SHALL measure the lookahead RL_Bot, and WHEN its 95th-percentile move time exceeds the Latency_Budget, THE evaluation report SHALL record the measurement, and Requirement 14 criterion 8 SHALL apply.
16. WHEN the Model_Manifest of RL_Bot has the model kind "policy-value", THE RL_Bot SHALL choose its moves as before this requirement.
17. THE Lookahead_Chooser SHALL leave Evo_Bot, the Engine rules and the strength bars of open question 9 unchanged.

### Requirement 25: Afterstate-value Model_Artifact and loading

**User Story:** As a developer, I want the new model to ship as a normal Model_Artifact with its own kind, so that the existing loader, registry and tooling carry it and the shipped policy-value model keeps working.

#### Acceptance Criteria

1. THE Model_Manifest of an afterstate-value model SHALL record the model kind "afterstate-value", the owning player identifier "rl-bot", the Supported_Sizes, the input encoding version "enc-v1", the search radius, `maxCandidates`, `passMinTurn`, the layer shapes, the Value_Perspective identifier, and the fields of Requirement 9 criterion 2 that are not specific to the policy-value kind.
2. THE Model_Artifact of an afterstate-value model SHALL not exceed the Size_Cap of RL_Bot, which is 1 MB.
3. WHEN the Inference_Engine loads an afterstate-value Model_Artifact, THE Inference_Engine SHALL verify the weight byte length, the SHA-256 checksum, the format version, the owner, the Size_Cap, the encoding version, the Value_Perspective identifier, the layer shapes against the architecture limits of Requirement 24 criterion 11, the search radius between 1 and 4, and `maxCandidates` between 1 and 128.
4. IF an afterstate-value Model_Artifact fails any check of criterion 3, THEN THE RL_Bot SHALL play the move that the Fallback_Player chooses for the same state and seed, and Requirement 10 SHALL apply.
5. THE Inference_Engine SHALL accept both the model kind "policy-value" and the model kind "afterstate-value" for the owner "rl-bot", SHALL accept only "heuristic-weights" for the owner "evo-bot", and SHALL select the chooser from the model kind of the loaded Model_Manifest.
6. WHEN a policy-value Model_Artifact for RL_Bot is loaded, THE Inference_Engine SHALL load and use it as before this requirement.
7. THE client registry, the learned-action chooser, the model information reader, the Arena agents, the latency benchmark and the finalize command SHALL support the model kind "afterstate-value".
8. FOR ALL valid afterstate-value Model_Manifest objects, serializing to JSON then parsing SHALL produce an equal object (round-trip property).
9. FOR ALL valid afterstate-value networks, exporting then loading SHALL produce a model that returns outputs equal within 1e-5 to those of the original model on the same input (round-trip property).
10. THE Python exporter SHALL write Model_Artifacts whose bytes equal those that the shared TypeScript exporter writes for the same network and metadata.
11. WHEN the client is built, THE build output SHALL contain no file of a Training_Checkpoint.

### Requirement 26: Lookahead_Trainer (batched afterstate self-play and TD(lambda))

**User Story:** As a developer, I want to train the afterstate value network by batched GPU self-play, so that the value learns from game outcomes through the Engine rules.

#### Acceptance Criteria

1. THE RL_Trainer SHALL accept the configuration field `trainer` with the values "lookahead" and "policy", SHALL default the field to "lookahead", and SHALL treat a Training_Checkpoint without the field as "policy".
2. WHERE `trainer` is "policy", THE RL_Trainer SHALL behave as before this requirement.
3. WHERE `trainer` is "lookahead", THE Self_Play_Generator SHALL at every ply build the Candidate_Set of every active game, generate the Afterstate_Batch with the Python_Engine, encode every Afterstate with the Python encoder, and evaluate the Afterstate_Value_Network once for the whole Afterstate_Batch.
4. THE Self_Play_Generator SHALL build the Candidate_Set in Python with the same candidate order as the Evo_Bot candidate generator (candidate equivalence property), using the search radius and the training candidate cap of the `lookahead` configuration section.
5. THE Self_Play_Generator SHALL choose each move by a softmax over the candidate scores with a temperature that decays linearly over the training iterations from `temperatureStart` (default 0.5) to `temperatureEnd` (default 0.1) during `temperatureDecayIterations`, and SHALL play a winning terminal candidate whenever one exists.
6. THE Self_Play_Generator SHALL give a terminal candidate that ends in a draw the score 0 and SHALL exclude a terminal candidate that ends in a loss unless every candidate loses.
7. THE Self_Play_Generator SHALL sample the moves of each game from a per-game pseudo-random stream derived from the Seed, the iteration and the game index, so that the stream of one game does not depend on the other games of the Game_Batch.
8. THE Lookahead_Trainer SHALL record, for every ply, the encoding of the chosen Afterstate, the identity of the mover, and the value that the network assigned to the chosen Afterstate at the time of play.
9. WHEN a game ends, THE Lookahead_Trainer SHALL compute the training target of every chosen Afterstate as the TD(lambda) return with `lambda` (default 0.8) and discount 1, from the perspective of the player to move in that Afterstate, using the exact game result (or the `scoreArea` result at `maxTurns`) as the terminal value.
10. THE Lookahead_Trainer SHALL train the Afterstate_Value_Network on the targets of criterion 9 with a mean squared error loss, SHALL use the replay window, batch size, replay ratio and learning rate of the `training` section, and SHALL clip every target to [-1, 1].
11. THE Lookahead_Trainer SHALL keep the seeded openings of Requirement 22, the Training_Checkpoint and resume behavior, the Training_Budget, the conformance gate at start, the log line style, the CUDA out-of-memory handling and the exit codes of the policy trainer.
12. IF a CUDA out-of-memory error occurs during Afterstate_Batch generation, THEN THE Lookahead_Trainer SHALL halve `gameBatchWidth` for the rest of the run, log the change, and continue, as the policy trainer does.
13. THE RL_Trainer SHALL validate the `trainer` field and every field of the `lookahead` section (search radius, training candidate cap, temperature bounds, `lambda`, games per iteration, warm start fields) at start, and IF a field is invalid, THEN THE RL_Trainer SHALL exit with a non-zero status and a message that names the field by its dotted name.
14. WHEN a run resumes from a Training_Checkpoint, THE RL_Trainer SHALL compare `trainer` and every field of the `lookahead` section that changes the generated data, and IF any differs from the recorded value, THEN THE RL_Trainer SHALL exit with a non-zero status, name the field with both values, and leave the Training_Checkpoint files unchanged.
15. THE RL_Trainer SHALL write, in every per-iteration log line of the Lookahead_Trainer, the value loss (`valueLoss`), the mean value of the chosen Afterstates (`meanChosenValue`), the mean candidate count per ply (`candidateCount`), the mean game length including Opening_Position plies, the fraction of games shorter than `shortGamePlies`, the share of games that White wins (`whiteWinShare`), the positions per second, and the seconds spent in Python_Engine work and in network inference.
16. IF the fraction of games shorter than `shortGamePlies` in an iteration is at least 0.5, THEN THE RL_Trainer SHALL write the warning line of Requirement 22 criterion 32.
17. THE Lookahead_Trainer SHALL export an afterstate-value Model_Artifact with the flag `experimental` set, using the manifest fields of Requirement 25.
18. WHEN the same Seed, configuration, dependency versions, Game_Batch width, network weights and Opening_Library are used in CPU mode, THE Lookahead_Trainer SHALL produce equal Training_Samples and equal Afterstate_Value_Network weights after the same number of iterations.
19. THE RL_Trainer SHALL leave Evo_Bot, the Evolution_Trainer, the Arena strength bars and the Engine rules unchanged.
20. FOR ALL games with outcomes in [-1, 1] and values in [-1, 1], THE TD(lambda) targets of criterion 9 SHALL lie in [-1, 1], SHALL equal the outcome from the viewpoint of the mover when `lambda` is 1, and SHALL equal the negated next chosen value (or the outcome at the last ply) when `lambda` is 0 (target property).

### Requirement 27: Throughput measurement and decision gate

**User Story:** As a developer, I want to know early how many self-play games the GTX 1660 produces in 4 hours with afterstate generation, so that I do not build a trainer that cannot finish enough games.

#### Acceptance Criteria

1. THE RL_Trainer tooling SHALL provide a benchmark command that generates an Afterstate_Batch with the Python_Engine and evaluates the default Afterstate_Value_Network on the selected device, for Game_Batch widths B in {32, 64, 128} and candidate counts K in {16, 32, 48}.
2. THE benchmark SHALL report, for each pair (B, K), the plies per second, the Afterstates per second, the seconds spent in Python_Engine work and in network inference per ply, the peak VRAM, and the estimated number of games per 4 hours, computed as plies per second times 14,400 divided by the assumed mean game length (default 150 plies, configurable, also reported for 241 plies).
3. THE benchmark SHALL run on positions taken from the Opening_Library and advanced by self-play, so that the board occupancy resembles training.
4. THE benchmark SHALL state the Throughput_Gate result: the gate passes WHEN the estimated games per 4 hours at the default `gameBatchWidth` and the default training candidate cap are at least 2000.
5. IF the Throughput_Gate fails, THEN THE benchmark SHALL name the largest pair (B, K) of the measured grid that reaches 2000 games per 4 hours (or state that none does), SHALL exit with a non-zero status, and the task that runs it SHALL end with a report to the user before the Lookahead_Trainer is built.
6. THE benchmark SHALL write its results to a file under `tools/training/reports`, and THE README of `tools/training` SHALL record the measured numbers.
7. THE benchmark SHALL be run before the Lookahead_Trainer self-play loop is implemented.

### Requirement 28: Optional warm start

**User Story:** As a developer, I want to optionally initialize the value network from Evo Bot data, so that the first self-play games are not played by a near-random network.

#### Acceptance Criteria

1. THE RL_Trainer SHALL accept the `lookahead.warmStart` configuration with the fields `method` ("off", "evo-eval" or "evo-outcomes"), `steps` and `games`, with the defaults "off", 0 and 200.
2. WHERE `method` is "evo-outcomes", THE RL_Trainer SHALL fit the Afterstate_Value_Network for `steps` optimizer steps to the TD(lambda) targets of Evo-versus-Evo games that Node generates on the TypeScript Engine with the shipped Evo_Bot artifact.
3. WHERE `method` is "evo-eval", THE RL_Trainer SHALL fit the Afterstate_Value_Network for `steps` optimizer steps to the tanh of the scaled Heuristic_Evaluator score of the Afterstates of the same games.
4. IF the Evo_Bot artifact that the warm start needs is missing or invalid, THEN THE RL_Trainer SHALL exit with a non-zero status and a message that names the file.
5. THE RL_Trainer SHALL derive the warm start games from the Seed, SHALL record the completion of the warm start in the Training_Checkpoint, and SHALL not repeat the warm start on resume.
6. THE RL_Trainer SHALL log the warm start loss at the start and at the end of the warm start.
7. WHERE `method` is "off", THE Lookahead_Trainer SHALL start from the initialized network without reading any Evo_Bot file.

### Requirement 29: Verification and documentation of the lookahead RL Bot

**User Story:** As a developer, I want automated checks and measured evidence for the lookahead RL Bot, so that I can trust the implementation and judge the strength honestly.

#### Acceptance Criteria

1. THE Golden_Vectors SHALL include afterstate cases generated by the TypeScript code: the Candidate_Set, the `enc-v1` encoding of each Afterstate (packed and expanded) and the Afterstate_Value_Network output of a fixture network, for board sizes 9 and 19, states before, at and after the life activation turn, and both colors to move.
2. THE Python encoder SHALL equal the TypeScript encoder bit for bit on the afterstate cases, and the Python Afterstate_Value_Network output SHALL equal the TypeScript output within 1e-5.
3. THE Python Candidate_Set SHALL equal the TypeScript Candidate_Set element by element on the golden cases and on seeded differential states.
4. FOR ALL reachable states and seeds, THE Lookahead_Chooser SHALL return an action that `applyAction` accepts, and SHALL return the same action on every call for the same state, seed and model.
5. FOR ALL reachable states in which a candidate wins, THE Lookahead_Chooser SHALL play a winning candidate, and FOR ALL reachable states in which every candidate loses, THE Lookahead_Chooser SHALL play a losing candidate, ranked as Evo_Bot ranks terminal candidates.
6. FOR ALL reachable states and seeds, WHEN the Afterstate_Value_Network returns the same constant for every Afterstate, THE Lookahead_Chooser SHALL choose among the best-scoring candidates with the same tie-break as Evo_Bot uses for equal scores.
7. THE loader tests SHALL cover the model kind "afterstate-value" (valid artifact, each defect of Requirement 25 criterion 3 rejected with the matching reason) and SHALL cover that a policy-value artifact for RL_Bot still loads and still selects the policy chooser.
8. THE trainer smoke test SHALL run one CPU iteration of the Lookahead_Trainer with a small network, two games and a short game limit, and SHALL check that the exported artifact loads through the TypeScript loader.
9. THE acceptance check SHALL run a latency benchmark of the lookahead RL_Bot on 19x19 positions and report the median and the 95th-percentile move time against the Latency_Budget.
10. THE acceptance check SHALL run the Lookahead_Trainer for 10 minutes on CUDA and report the value loss of the first and of the last three iterations, the mean chosen value, the short-game fraction, the white win share and the positions per second, and SHALL run a quick Arena of at most 20 games against Do Better Bob and at most 20 games against Proliferator, as evidence and not as a guarantee of reaching the strength bars.
11. THE README of `tools/training` SHALL document how to train the lookahead RL Bot with a fresh checkpoint directory (for example `tools/training/checkpoints/rl-bot-v3`), how to install, evaluate and finalize the resulting artifact, the measured numbers of the Introduction, and the throughput numbers of Requirement 27.
