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

The default configuration (`rl/config.default.json`) sets `trainingBudgetSeconds` to 14400 (4 hours), a 32-channel 4-block network, `gpuMemoryLimitGB` 5 and a checkpoint every 10 minutes. The trainer samples timing first and logs estimates, then runs iterations until the budget is used. It finishes the current batch, writes a checkpoint, exports the Model_Artifact and exits 0.

```powershell
tools/training/.venv/Scripts/python tools/training/rl/train.py
```

Useful flags: `--config cfg.json` (JSON merged over the defaults), `--run-dir`, `--checkpoint-dir` (default `tools/training/checkpoints/rl-bot`), `--out` (artifact directory, default `tools/training/runs/rl-bot/artifact`), `--stop-after-iterations N`. Override the budget with a config file, for example `{"trainingBudgetSeconds": 600}` for a ten minute smoke run.

Exit codes: 0 success or budget stop, 1 conformance failure, 2 invalid configuration, 3 checkpoint problem, 4 repeated CUDA out-of-memory, 5 GPU memory limit exceeded, 6 other runtime failure. On a first CUDA out-of-memory the trainer halves `gameBatchWidth` once and logs it.

### Resume

Training that was interrupted, or that stopped on the budget, continues from the newest verified checkpoint (the last two are kept):

```powershell
tools/training/.venv/Scripts/python tools/training/rl/train.py --resume
```

A checkpoint directory that already holds checkpoints is refused without `--resume` (or another `--checkpoint-dir`). Only `trainingBudgetSeconds` and `runtime.checkpointMinutes` may differ on resume, so pass a larger `trainingBudgetSeconds` in a config file to continue a finished run.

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
| `openingShare` | 0.5 | Share of games per iteration that start from an opening (0 to 1) |
| `schedule` | `linear` | `linear`: `max(floor, share * (1 - i / decayIterations))`. `step`: `share` below `stepIteration`, `floor` from there on |
| `openingShareFloor` | 0.1 | Lowest share (must not exceed `openingShare`) |
| `decayIterations` | 40 | Length of the linear decay |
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

### Caveat: weak self-play signal


With seeded openings enabled this is reduced, because many games start from a mid-game position. Once Life activates (turn 15 with the current `DEFAULT_CONFIG`), sparse positions can leave a player without legal placements, so games can end quickly, often by consecutive passes. Self-play from those games gives a weak, noisy learning signal for RL. Check the per-iteration log (`rl-bot` run directory) for game lengths, and treat the result as experimental until the Arena says otherwise. Evo Bot is less sensitive because it scores games against Bob.

## Train Evo Bot

```powershell
npm run evo -w @go-life/training -- --budget-seconds 14400
```

The default `budgetSeconds` is 14400. Flags are the config fields in kebab-case (`--population-size 64`) and override `--config file.json`. Checkpoints go to `tools/training/checkpoints/evo-bot`, the exported artifact to its `model` subdirectory unless `--out <dir>` is given. Resume with:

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
