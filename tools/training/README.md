# Training tools

Offline tools for the two learned opponents, RL Bot (`rl-bot`) and Evo Bot (`evo-bot`). Training runs, Arena runs and committing trained artifacts are manual steps. This file describes them.

Reference_Machine: Windows x64, NVIDIA GTX 1660 (6 GB, compute capability 7.5), Python 3.10, Node 24. All commands below run from the repository root in PowerShell.

## Setup

```powershell
npm install
py -3.10 -m venv tools/training/.venv
tools/training/.venv/Scripts/python -m pip install -r tools/training/rl/requirements.txt
```

The requirements file pins the CUDA 12.1 build of torch. `tools/training/.venv/`, `tools/training/checkpoints/` and `tools/training/runs/` are git-ignored.

## Scripts

Root scripts:

| Script | Effect |
| --- | --- |
| `npm run golden:check` | Regenerates the golden vectors in a temp directory and compares bytes with `tools/training/fixtures/golden/` |
| `npm run training:typecheck` | Type-checks the training package |
| `npm run training:test` | Runs the training package tests (vitest) |

Package scripts (`npm run <name> -w @go-life/training -- <flags>`): `golden`, `golden:check`, `evo`, `arena`, `finalize`, `latency`, `latency:generate`, `openings`.

All of them run `node --import tsx <file>`. The `tsx` launcher binary spawns a child process, and in some shells (seen on the Reference_Machine) the child's output was lost, so `npm run arena` and `npm run finalize` appeared to do nothing. Invoking Node directly avoids that. Output goes to stdout, errors to stderr with a non-zero exit code.

## Golden vectors

The golden files pin the TypeScript Engine behavior that the Python engine (`pyengine`) must match. Regenerate them after any change to the Engine rules, `DEFAULT_CONFIG` or the position encoding, and commit the result:

```powershell
npm run golden -w @go-life/training         # regenerate
npm run golden:check                        # verify they are current (also run by CI-style checks)
```

The RL trainer runs a conformance gate at startup (`rl/conformance.py`) and exits non-zero naming the first diverging case if the golden files are stale or `pyengine` disagrees. To run the Python suite:

```powershell
cd tools/training/rl
../.venv/Scripts/python -m pytest
```

## Train RL Bot (4 hour budget on the GTX 1660)

RL Bot has two trainers, chosen by the top-level config field `trainer`:

- `"lookahead"` (the default): the lookahead RL Bot, described in the next section.
- `"policy"`: the older policy-value trainer. It is kept and still works, but it is the older path. Its sections are marked "older path" below.

The default configuration (`rl/config.default.json`) sets `trainer` to `"lookahead"`, `iterations` to 1000, `trainingBudgetSeconds` to 14400 (4 hours), `gpuMemoryLimitGB` 5 and a checkpoint every 10 minutes. The training defaults are `replayRatio` 1, `learningRate` 0.0003 and `replayWindow` 20000. The trainer samples timing first and logs estimates, then runs iterations until the budget is used. It finishes the current batch, writes a checkpoint, exports the Model_Artifact and exits 0.

```powershell
tools/training/.venv/Scripts/python tools/training/rl/train.py
```

### Lookahead RL Bot (default trainer)

**What it is.** The bot does not output a policy. A small network, the Afterstate_Value_Network, scores a position after a candidate move: the value for the player to move in that afterstate. At play time the bot builds a candidate set of empty points near existing stones (`lookahead.searchRadius`, default 2), plus pass. It applies each candidate with the Engine and picks one by the afterstate values (sampled with a temperature during training). Training is TD(lambda) self-play on those afterstate values (`lookahead.lambda` 0.8).

**Why.** The policy trainer had to learn captures, Life generations and the effect of each move from outcomes alone, and its policy collapsed or stayed near uniform (see the measured numbers below). The afterstate design moves that work out of the network:

- The Engine handles Life and captures. The network sees the position after the Engine has applied the move, so it never has to predict what a move does.
- The komi bias cancels within a position. All candidates of one decision are compared by values of afterstates that share the same board and the same komi, so a constant offset in the value (for example White winning more often because of komi) does not change which candidate is best.

**Config.** The `lookahead` section of `rl/config.default.json`:

| Field | Default | Meaning |
| --- | --- | --- |
| `searchRadius` | 2 | Candidate points lie within this distance of existing stones |
| `maxCandidates` | 16 | Candidate cap during self-play |
| `playMaxCandidates` | 32 | Candidate cap at play time (written to the manifest) |
| `temperatureStart`, `temperatureEnd`, `temperatureDecayIterations` | 0.5, 0.1, 100 | Choice temperature during self-play and its decay |
| `lambda` | 0.8 | TD(lambda) return parameter |
| `gamesPerIteration` | 128 | Self-play games per iteration |
| `channels`, `blocks`, `valueHidden` | 16, 2, 32 | Size of the Afterstate_Value_Network (the default "2x16") |
| `warmStart` | `{"method": "off", "steps": 0, "games": 200}` | Optional warm start, see below |

The policy-specific fields (`network`, entropy and the bounded policy loss) are ignored in lookahead mode. `training.replayWindow` defaults to 20000. The design suggests 60000 for lookahead, because TD targets from older positions stay usable. The default is not changed, so set it in a config file (see the 4-hour command below).

**Throughput benchmark.** `rl/bench_lookahead.py` times the self-play loop for combinations of game batch width B and candidate count K. Summary of the full table: at B=64, K=16 the loop reaches 440 plies/s, which is about 42,000 games in 4 hours at 150 plies per game. The Engine (Node, TypeScript) takes 92 to 94% of the time, the network takes the rest. The full table is in `tools/training/reports/lookahead-throughput.md` and `.json`.

**Latency at play time.** Measured in the Arena latency benchmark on the Reference_Machine, in a browser-like worker:

| Setting | Median | p95 |
| --- | --- | --- |
| Default (2 blocks x 16 channels, 32 candidates) | 88.9 ms | 97.8 ms (late phase 100.9 ms) |
| Fallback: 12 channels, 32 candidates | | 63.8 ms |
| Fallback: 16 channels, 16 candidates | | 50.6 ms |

The fallbacks are there if the default turns out too slow on other hardware. `playMaxCandidates` can be lowered without invalidating a checkpoint.

**Measured numbers.** These come from one machine and short runs. They are evidence, not a guarantee.

Policy trainer, for comparison (older path):

| Run | Result |
| --- | --- |
| Old unbounded loss | Arena: 0/50 vs UCT, 35% vs Bob, 30% vs Proliferator, 0/100 vs Evo Bot |
| Bounded loss | Entropy flat at 5.25 to 5.5. Quick Arena: 11% vs Bob, 6% vs Proliferator, 0/20 vs Evo Bot |

Lookahead trainer, 10-minute CUDA acceptance run (`tools/training/runs/accept26_24`):

| Measure | Value |
| --- | --- |
| Iterations | 22 |
| `valueLoss` | 0.128 falling to 0.035 |
| Game length | 88 to 117 plies |
| Short-game fraction | 0.04 to 0.14 |
| White win share | 0.61 to 0.81 |
| Positions per second | about 215 (the benchmark shows more, see below) |
| Quick Arena after about 10 minutes | 67% vs Bob (100 games), 87% vs Proliferator (100 games), 9/20 vs Evo Bot, 1 UCT game at 50 ms |

The 215 positions/s are below the benchmark figure because batch occupancy was only 0.22 to 0.33: games finish at different times, so the batch is not full. The Engine still took about 94% of the time. The single UCT game is not meaningful. This is one short run. It shows that the approach learns quickly from the start. It does not show how strong a 4-hour model will be.

**Arena game counts.** The matchup flags are separate: `--games-uct` (default 50), `--games-bob` (100), `--games-proliferator` (100) and `--games-other` (100, which only sets the RL Bot against Evo Bot matchup). In the acceptance run `--games-other 20` therefore left Bob and Proliferator at 100 games each. To shorten a quick Arena, pass all of the flags, for example `--games-uct 2 --games-bob 20 --games-proliferator 20 --games-other 20`. Source: `tools/training/src/arena/cli.ts`.

**Fresh 4-hour run (lookahead).** Use new directories, because an old policy checkpoint cannot be resumed as a lookahead run. `--config` merges a JSON file over the defaults, so a file with only the changed field is enough. From the repository root:

```powershell
New-Item -ItemType Directory -Force tools/training/runs/rl-bot-v3 | Out-Null
'{"training": {"replayWindow": 60000}}' | Set-Content -Encoding ascii tools/training/runs/rl-bot-v3/config.json
tools/training/.venv/Scripts/python tools/training/rl/train.py `
  --config tools/training/runs/rl-bot-v3/config.json `
  --checkpoint-dir tools/training/checkpoints/rl-bot-v3 `
  --run-dir tools/training/runs/rl-bot-v3 `
  --out tools/training/runs/rl-bot-v3/artifact
```

The budget is the default 14400 s. The Opening_Library must exist (see "Seeded openings"). Then install the artifact over the old policy-value model, run the Arena and finalize:

```powershell
$d = "packages/client/public/models/rl-bot"
New-Item -ItemType Directory -Force $d | Out-Null
Copy-Item tools/training/runs/rl-bot-v3/artifact/* $d -Force
npm run arena -w @go-life/training -- --player rl-bot --workers 4
npm run finalize -w @go-life/training -- --player rl-bot
```

The copy replaces `manifest.json` and `weights.bin`, so the old policy-value model is gone from the working tree (git still has it). If the run stops early, continue it with `--resume` and the same `--config`, `--checkpoint-dir` and `--run-dir`.

**Optional warm start.** `lookahead.warmStart.method` can start the network from Evo Bot instead of random weights. The default is `"off"`, which reads no Evo Bot file and changes nothing.

| Method | What it does |
| --- | --- |
| `off` | No warm start (default) |
| `evo-outcomes` | Node plays Evo-versus-Evo games (`games`, default 200) with the shipped Evo Bot. The network is fit for `steps` Adam steps to the TD(lambda) targets of the chosen afterstates, where the bootstrap value is Evo Bot's own evaluation squashed to the value range |
| `evo-eval` | Same games, the network is fit to the squashed Evo Bot evaluation itself |

Trade-off: a warm start gives the network a sensible first value function, so early self-play games are less random. It also ties the start to Evo Bot's habits and its evaluation scale, and it costs the time of the games and the fit. The warm start runs once. Its completion is stored in the checkpoint and it is skipped on resume. Example config: `{"lookahead": {"warmStart": {"method": "evo-outcomes", "steps": 2000, "games": 200}}}`. Evo Bot's model must be installed in `packages/client/public/models/evo-bot` first.

**Resume rules for lookahead fields.** In lookahead mode, `--resume` refuses a configuration whose `trainer` differs from the checkpoint's, and any `lookahead.*` field that differs, with one exception: only `lookahead.playMaxCandidates` may differ. The other fields of `RESUME_MAY_DIFFER` listed under "Resume" below still apply. A checkpoint without a `trainer` field was written by the policy trainer. In policy mode the `lookahead` section is ignored.

### Policy trainer (older path)

The sections below up to "Train Evo Bot" describe the policy-value trainer (`"trainer": "policy"`). They are kept for that path. The seeded openings section also applies to the lookahead trainer.

```powershell
tools/training/.venv/Scripts/python tools/training/rl/train.py --config policy.json   # policy.json: {"trainer": "policy"}
```

Useful flags: `--config cfg.json` (JSON merged over the defaults), `--run-dir`, `--checkpoint-dir` (default `tools/training/checkpoints/rl-bot`), `--out` (artifact directory, default `tools/training/runs/rl-bot/artifact`), `--stop-after-iterations N`. Override the budget with a config file, for example `{"trainingBudgetSeconds": 600}` for a ten minute smoke run.

Exit codes: 0 success or budget stop, 1 conformance failure, 2 invalid configuration, 3 checkpoint problem, 4 repeated CUDA out-of-memory, 5 GPU memory limit exceeded, 6 other runtime failure. On a first CUDA out-of-memory the trainer halves `gameBatchWidth` once and logs it.

### Fresh 4-hour run after the loss change (older path)

This is the policy trainer command, for the older path. For the default lookahead trainer see "Fresh 4-hour run (lookahead)". Add `--config` with `{"trainer": "policy"}` to this command. The checkpoint in `tools/training/checkpoints/rl-bot` was written with the old policy loss and cannot be resumed (see "Bounded policy loss" below). Start a new run with new directories. From the repository root:

```powershell
tools/training/.venv/Scripts/python tools/training/rl/train.py `
  --checkpoint-dir tools/training/checkpoints/rl-bot-v2 `
  --run-dir tools/training/runs/rl-bot-v2 `
  --out tools/training/runs/rl-bot-v2/artifact
```

The defaults already give a 4 hour budget (14400 s). The Opening_Library at `tools/training/runs/openings/library-19.json` must exist (see "Seeded openings"). After the run, install the artifact, run the Arena and finalize:

```powershell
$d = "packages/client/public/models/rl-bot"
New-Item -ItemType Directory -Force $d | Out-Null
Copy-Item tools/training/runs/rl-bot-v2/artifact/* $d
npm run arena -w @go-life/training -- --player rl-bot --workers 4
npm run finalize -w @go-life/training -- --player rl-bot
```

If the run stops early (exit code other than 0), continue it with `--resume` and the same `--checkpoint-dir` and `--run-dir`.

Run the trainer in a terminal you can read back, but do not rely on the console. A venv Python started from some shells or tools can swallow console output. `log.jsonl` in the run directory is the reliable record, one JSON line per event.

### Resume

This applies to both trainers. For the extra `lookahead.*` rule see "Resume rules for lookahead fields". Training that was interrupted, or that stopped on the budget, continues from the newest verified checkpoint (the last two are kept):

```powershell
tools/training/.venv/Scripts/python tools/training/rl/train.py --resume
```

A checkpoint directory that already holds checkpoints is refused without `--resume` (or another `--checkpoint-dir`). Only these fields may differ on resume: `iterations`, `trainingBudgetSeconds`, `runtime.checkpointMinutes`, `runtime.device`, `runtime.cpuThreads`, `runtime.gpuMemoryLimitGB`, `selfPlay.gameBatchWidth`, `selfPlay.compareBackends` and `training.entropyWarn`. A checkpoint that lacks `training.normalizeAdvantages` or `training.logpFloor`, or holds different values, is refused with a message naming the field. Pass a larger `trainingBudgetSeconds` in a config file to continue a finished run.

### Seeded openings
**Why.** Self-play of an untrained network on the empty 19x19 board gives almost no usable data. Measured games end at ply ~17-19: the network scatters stones, all of them die at the first Life generation (turn 15), and a lone stone on an empty board dies and recreates the empty board. To get structured data, a share of the self-play games starts from an Opening_Position taken partway through a seeded Proliferator-versus-Proliferator game.

Measured numbers (CUDA, random-init network):

| Setup | Mean total game length |
| --- | --- |
| Empty board only (share 0) | ~17-19 plies |
| Opening share 0.5 | ~117 plies |
| Opening share 1.0 | ~200 plies |
| Proliferator vs Proliferator (reference, no network) | ~241 plies |

**Generate the library** (Node, TypeScript Engine). The RL trainer needs it before the first run with a positive opening share:
```powershell
npm run openings -w @go-life/training -- --workers 4
```
Generation took about 0.1 s per position on 4 workers, so the default ~4000 positions (2000 per side to move) take about 7 minutes. Flags and defaults:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--seed` | 1 | Library seed. Each game seed is `deriveSeed(seed, gameIndex)`. The same seed, configuration and `engineVersion` give a byte-identical file |
| `--per-side` | 2000 | Positions per side to move |
| `--board-size` | 19 | Board size |
| `--ply-min`, `--ply-max` | 20, 120 | Ply range of the stored positions |
| `--post-activation-share` | 0.5 | Share of positions taken after Life activation (turn 15) |
| `--bob-mix-share` | 0 | Share of games where Bob replaces one of the Proliferator agents |
| `--workers` | CPU count minus 1 | Worker threads |
| `--out` | `tools/training/runs/openings/library-19.json` | Output file, written atomically |

**Config defaults** (`openings` section of `rl/config.default.json`, validated at startup):

| Field | Default | Meaning |
| --- | --- | --- |
| `enabled` | true | Turns seeded openings on or off |
| `libraryPath` | `runs/openings/library-19.json` | Library path, relative to `tools/training` |
| `openingShare` | 0.9 | Share of games per iteration that start from an opening (0 to 1) |
| `schedule` | `linear` | `linear`: `max(floor, share * (1 - i / decayIterations))`. `step`: `share` below `stepIteration`, `floor` from there on |
| `openingShareFloor` | 0.5 | Lowest share (must not exceed `openingShare`) |
| `decayIterations` | 200 | Length of the linear decay |
| `stepIteration` | 20 | Switch iteration for the step schedule |
| `plyRange` | [20, 120] | Accepted ply range of positions in the library (maximum must be below `maxTurns`) |
| `shortGamePlies` | 30 | Games shorter than this count as short in the log |

Set `"openings": {"enabled": false}` or `openingShare` to 0 to train from the empty board only. The trainer loads the library only if some remaining iteration has a positive share.

**Log fields** (per-iteration record in the run log):
- `openingShare`: the scheduled share for this iteration.
- `openingGames`: number of games that started from an opening. `null` when the counts are unknown (iterations resumed from an older log).
- `meanGameLength`: mean total plies per game, including the plies from the opening.
- `meanNetworkPlies`: mean plies chosen by the network (total minus opening plies). This is the figure that reflects what the network actually learns from.
- `shortGamePlies` and `shortGameFraction`: the threshold and the fraction of games that ended below it. The trainer prints a warning when the fraction is high.

With a healthy run, `meanGameLength` is well above 17-19 early on, and `meanNetworkPlies` and `shortGameFraction` improve as the share decays.

**Regenerate on engine change.** The library header records the `engineVersion` hash. The trainer refuses a library whose hash differs from the golden `engineVersion`, with a message that names the regenerate command. After any change to the Engine rules, `DEFAULT_CONFIG` or the encoder, regenerate the golden vectors first (`npm run golden -w @go-life/training`), then the library (`npm run openings -w @go-life/training`).

**Resume restrictions.** `--resume` is refused when:
- the checkpoint was written before seeded openings existed (no `openings` record, treated as `enabled: false`) and the run uses a positive share. Start a new run in a new checkpoint directory, or disable openings;
- the `openings` configuration differs from the checkpoint's (only `libraryPath` may differ);
- the library file's SHA-256 differs from the one recorded in the checkpoint.

Regenerating the library therefore means starting a new run, unless the bytes are identical.

### Bounded policy loss (older path)

This section applies to `"trainer": "policy"` only.

**The change.** The policy term used to be `-(z - v) * log pi(a)`, which is unbounded when `pi(a)` becomes small. The new term bounds it in three ways:
- the advantage `z - v.detach()` is normalized to zero mean and unit population standard deviation over the valid records of a step (`+ 1e-8` in the denominator);
- for records with a negative advantage, `log pi(a)` is clamped from below at `logpFloor`, so a pushed-down action stops contributing gradient once `pi(a)` is below `exp(logpFloor)` (default 0.001);
- fewer than 2 valid records give a zero policy term.

The value term, entropy term, masking and temperature handling are unchanged. The policy loss in a step is therefore at most (largest used advantage) x (absolute floor), which the log reports as `policyBound`.

**Why.** The first full 4-hour run collapsed. `policyLoss` went from about -0.4 to between -100 and -435, and the entropy sat near 0.1. A 10-minute diagnostic with the old loss showed the same thing quickly: entropy fell from 2.27 to 0.50 in 4 iterations and `policyLoss` reached -24. The value loss stayed at about 0.3 to 0.6, so the value head did not explain it.

**New config fields** (`training` section, `rl/config.default.json`):

| Field | Default | Meaning |
| --- | --- | --- |
| `normalizeAdvantages` | true | Normalize the advantages per step. `false` uses the raw `z - v` |
| `logpFloor` | `log(0.001)` = -6.9078 | Lower clamp of `log pi(a)` for negative advantages. At most 0. `-Infinity` (no floor) is allowed for this field only |
| `entropyWarn` | 0.5 | Mean policy entropy below this value writes a warning line. At least 0 |

Other defaults changed with the loss: `iterations` 1000, `training.replayRatio` 1 (was 2), `training.learningRate` 0.0003 (was 1e-3), `training.replayWindow` 20000, `openings.openingShare` 0.9, `openings.openingShareFloor` 0.5, `openings.decayIterations` 200 (were 0.5, 0.1, 40). The old `iterations` default was 100. `normalizeAdvantages` and `logpFloor` must match on resume. `entropyWarn` may differ.

**New log fields** (per-iteration record in `log.jsonl`, next to `entropy` and `policyLoss`):
- `advMean`, `advStd`: mean and standard deviation of the raw advantage `z - v`. With normalization on, the used advantage has mean 0 and standard deviation 1.
- `policyCutFraction`: mean over the steps of the fraction of records cut by the floor (zero gradient). A value near 1 means the floor is silencing most of the policy signal.
- `policyLossMin`: the most negative policy loss of any step in the iteration.
- `policyBound`: the largest bound over the steps. `policyLossMin >= -policyBound` must hold.

**Entropy warning.** When the mean policy entropy of an iteration is below `training.entropyWarn`, the trainer writes `warning: iteration N: mean policy entropy X is below training.entropyWarn Y`. It is a log line only and does not stop training. It marks the collapse seen in the old run.

**Diagnostic check.** Run a short run (`{"trainingBudgetSeconds": 600}` in a config file, new checkpoint and run directories), then:

```powershell
tools/training/.venv/Scripts/python tools/training/rl/diagnostic_check.py tools/training/runs/diag23
```

It reads `log.jsonl`, prints per iteration the entropy, `policyLoss`, `policyLossMin`, `policyBound` and `policyCutFraction`, then the entropy after iteration 5 (the last record if the run is shorter), the `policyLoss` range, the largest `policyCutFraction` and whether `policyLossMin >= -policyBound` held. Flags: `--entropy-threshold` (default 1.0), `--after-iteration` (default 5). Exit code 0 on pass, 1 if the entropy is below the threshold or the bound is violated, 2 if the log has no iteration records.

**Acceptance numbers** (10-minute CUDA diagnostic with the new loss, `tools/training/runs/diag23`, iterations 0 to 4):

| Measure | Old loss (10-minute diagnostic) | New loss (`diag23`) |
| --- | --- | --- |
| Entropy | 2.27 falling to 0.50 in 4 iterations | 5.35, 5.38, 5.36, 5.36, 5.28 |
| `policyLoss` | down to -24 | between -0.023 and -0.073 |
| `policyLossMin` | not logged | about -0.2, against a bound of about 18-20 |
| `policyCutFraction` | not logged | 0.05 to 0.11 |
| `valueLoss` | about 0.3 to 0.6 | 0.50 to 0.64 |
| Game length | not recorded | 161 to 196 plies |
| White wins | not recorded | 85% to 89% |

**Caveat.** An entropy near 5.3 is close to a uniform policy over the roughly 300 empty points (ln 300 is about 5.7). After 5 iterations the policy has barely moved. The check shows that the collapse is gone, not that the bot is learning. Over a long run, watch the entropy trend down slowly instead of crashing, and judge strength with the Arena. Reaching the strength bars is a goal and is not guaranteed.

**Old checkpoint.** `tools/training/checkpoints/rl-bot` was written with the old loss and cannot be resumed (Requirement 23.13). Start a fresh run in a new checkpoint directory, see "Fresh 4-hour run after the loss change".

### Caveat: weak self-play signal


With seeded openings enabled this is reduced, because many games start from a mid-game position. Once Life activates (turn 15 with the current `DEFAULT_CONFIG`), sparse positions can leave a player without legal placements, so games can end quickly, often by consecutive passes. Self-play from those games gives a weak, noisy learning signal for RL. Check the per-iteration log (`rl-bot` run directory) for game lengths, and treat the result as experimental until the Arena says otherwise. Evo Bot is less sensitive because it scores games against Bob.

## Train Evo Bot

```powershell
npm run evo -w @go-life/training -- --budget-seconds 14400
```

The default `budgetSeconds` is 14400. Flags are the config fields in kebab-case (`--population-size 64`) and override `--config file.json`. Checkpoints go to `tools/training/checkpoints/evo-bot`, the exported artifact to its `model` subdirectory unless `--out <dir>` is given. The default is fixed to that folder whatever the working directory. A relative `--checkpoint-dir` or `--out` is resolved against the working directory, which is `tools/training` when the command runs through `npm run -w`. Resume with:

```powershell
npm run evo -w @go-life/training -- --resume
```

## Install a trained model

The client and the Arena read `packages/client/public/models/<player-id>/manifest.json` and `weights.bin`. Copy the exported files there:

```powershell
$d = "packages/client/public/models/rl-bot"
New-Item -ItemType Directory -Force $d | Out-Null
Copy-Item tools/training/runs/rl-bot/artifact/* $d
```

Use `evo-bot` and `tools/training/checkpoints/evo-bot/model` for Evo Bot. Never ship anything from `checkpoints/`. Only the two artifact files per player belong in `public/models`.

## Arena and finalize

The Arena plays each learned player against UCT MCTS, Do Better Bob and Proliferator with alternating colors, using the TypeScript Engine. It plays two timed sample games per matchup and prints the estimated wall-clock time before the first real game. It also runs the latency benchmark.

```powershell
npm run arena -w @go-life/training -- --player both --workers 4
```

Flags: `--player rl-bot|evo-bot|both`, `--models-dir`, `--out-dir` (default `./reports` under the current directory, so `tools/training/reports` when run through npm), `--workers N`, `--seed N`, `--board-size 9|13|19`, `--max-turns N`, `--games-uct|--games-bob|--games-proliferator|--games-other N`, `--uct-budget <ms>`, `--latency-budget <ms>` (at most 300), `--repetitions N`, `--skip-latency`. Reports are written as JSON and Markdown.

`finalize` reads the report and rewrites only the `experimental` field of the model manifest: a player that misses a minimum bar stays `experimental: true`.

```powershell
npm run finalize -w @go-life/training -- --player rl-bot
npm run finalize -w @go-life/training -- --player evo-bot
```

Flags: `--player rl-bot|evo-bot`, `--models-dir`, `--report <file>` (default `reports/<player>.json`). A missing report keeps the model experimental.

## Release run order

1. `npm run golden:check` and `npm run training:test`. Fix or regenerate golden files first if they are stale.
2. Train RL Bot (4 hours) and Evo Bot (4 hours). Run them one after the other, because both use the CPU.
3. Install both artifacts into `packages/client/public/models/`.
4. `npm run arena -w @go-life/training -- --player both`.
5. `npm run finalize -w @go-life/training -- --player rl-bot`, then the same for `evo-bot`.
6. Commit the two artifact directories under `packages/client/public/models/`, then run `npm run build` and `npm test`.
