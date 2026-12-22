/**
 * Arena CLI (Requirements 15.1 to 15.12).
 *
 *   tsx src/arena/cli.ts --player rl-bot|evo-bot|both [--models-dir <dir>] [--out-dir <dir>]
 *       [--workers N] [--seed N] [--board-size 9|13|19] [--max-turns N]
 *       [--games-uct N] [--games-bob N] [--games-proliferator N] [--games-other N]
 *       [--uct-budget <ms>] [--latency-budget <ms, at most 300>] [--repetitions N] [--skip-latency]
 *
 * Plays two timed sample games per matchup, prints the estimated wall-clock time, then runs the
 * matchups and the latency benchmark and writes `<out-dir>/<player>.json` and `<player>.md`.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { DEFAULT_CONFIG } from '@go-life/engine';
import type { GameConfig } from '@go-life/engine';
import { fsSource, loadArtifact, SIZE_CAP_BYTES } from '@go-life/learned';
import { DEFAULT_MODELS_DIR, DEFAULT_UCT_BUDGET_MS, createAgent, uctSpec } from './agents';
import type { LearnedId } from './bars';
import { runLatencyBenchmark, referenceMachine } from './latency';
import { DEFAULT_ARENA_MAX_TURNS, playMatchGame } from './match';
import type { MatchConfig } from './match';
import { createArenaPool, matchupTasks, runMatchup } from './pool';
import type { MatchupResult, MatchupSpec } from './pool';
import { buildReport, renderMarkdown, serializeReport } from './report';

/** Default game counts (Requirement 15.4). */
export const DEFAULT_GAMES = { uct: 50, bob: 100, proliferator: 100, other: 100 } as const;
const SAMPLE_GAMES_PER_MATCHUP = 2;

export interface ArenaOptions {
  players: LearnedId[];
  modelsDir: string;
  outDir: string;
  workers: number;
  seed: number;
  boardSize: 9 | 13 | 19;
  maxTurns: number;
  games: { uct: number; bob: number; proliferator: number; other: number };
  uctBudgetMs: number;
  latencyBudgetMs?: number;
  repetitions?: number;
  skipLatency: boolean;
}

export function defaultArenaOptions(): ArenaOptions {
  return {
    players: ['rl-bot', 'evo-bot'],
    modelsDir: DEFAULT_MODELS_DIR,
    outDir: join(process.cwd(), 'reports'),
    workers: Math.max(1, cpus().length - 1),
    seed: 1,
    boardSize: 19,
    maxTurns: DEFAULT_ARENA_MAX_TURNS,
    games: { ...DEFAULT_GAMES },
    uctBudgetMs: DEFAULT_UCT_BUDGET_MS,
    skipLatency: false,
  };
}

const int = (flag: string, v: string, min: number): number => {
  const n = Number(v);
  if (!Number.isSafeInteger(n) || n < min) throw new Error(`${flag} must be an integer of at least ${min}, got "${v}"`);
  return n;
};

/** Parses argv (without node and script). Throws an `Error` naming the problem. */
export function parseArenaArgs(argv: readonly string[]): ArenaOptions {
  const o = defaultArenaOptions();
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i]!;
    if (flag === '--skip-latency') {
      o.skipLatency = true;
      continue;
    }
    const v = argv[++i];
    if (v === undefined) throw new Error(`option ${flag} needs a value`);
    switch (flag) {
      case '--player':
        if (v === 'both') o.players = ['rl-bot', 'evo-bot'];
        else if (v === 'rl-bot' || v === 'evo-bot') o.players = [v];
        else throw new Error(`--player must be rl-bot, evo-bot or both, got "${v}"`);
        break;
      case '--models-dir': o.modelsDir = v; break;
      case '--out-dir': o.outDir = v; break;
      case '--workers': o.workers = int(flag, v, 1); break;
      case '--seed': o.seed = int(flag, v, 0); break;
      case '--board-size': {
        const n = int(flag, v, 1);
        if (n !== 9 && n !== 13 && n !== 19) throw new Error('--board-size must be 9, 13 or 19');
        o.boardSize = n;
        break;
      }
      case '--max-turns': o.maxTurns = int(flag, v, 1); break;
      case '--games-uct': o.games.uct = int(flag, v, 1); break;
      case '--games-bob': o.games.bob = int(flag, v, 1); break;
      case '--games-proliferator': o.games.proliferator = int(flag, v, 1); break;
      case '--games-other': o.games.other = int(flag, v, 1); break;
      case '--uct-budget': o.uctBudgetMs = int(flag, v, 1); break;
      case '--latency-budget': o.latencyBudgetMs = Number(v); break;
      case '--repetitions': o.repetitions = int(flag, v, 1); break;
      default: throw new Error(`unknown option ${flag}`);
    }
  }
  return o;
}

/** The matchups of a learned player (Requirements 15.1, 15.2, 15.4): UCT MCTS, Bob, Proliferator, and RL Bot against Evo Bot. */
export function matchupPlan(player: LearnedId, o: Pick<ArenaOptions, 'games' | 'seed' | 'uctBudgetMs'>): MatchupSpec[] {
  const specs: Array<{ opponent: string; games: number }> = [
    { opponent: uctSpec(o.uctBudgetMs), games: o.games.uct },
    { opponent: 'do-better-bob', games: o.games.bob },
    { opponent: 'proliferator', games: o.games.proliferator },
  ];
  if (player === 'rl-bot') specs.push({ opponent: 'evo-bot', games: o.games.other });
  return specs.map((s, id) => ({ id, learned: player, opponent: s.opponent, games: s.games, seed: o.seed }));
}

function gameOverrides(o: Pick<ArenaOptions, 'boardSize'>): Partial<GameConfig> {
  return o.boardSize === DEFAULT_CONFIG.size ? {} : { size: o.boardSize };
}

/** Plays two sample games per matchup in this process and returns the estimated total wall-clock seconds. */
export async function estimateWallClock(
  plans: readonly MatchupSpec[],
  match: MatchConfig,
  o: Pick<ArenaOptions, 'modelsDir' | 'workers'>,
): Promise<number> {
  let total = 0;
  for (const spec of plans) {
    const learned = await createAgent(spec.learned, { modelsDir: o.modelsDir });
    const opp = await createAgent(spec.opponent, { modelsDir: o.modelsDir });
    const tasks = matchupTasks({ ...spec, games: SAMPLE_GAMES_PER_MATCHUP });
    let seconds = 0;
    for (const t of tasks) {
      const learnedBlack = t.black === spec.learned;
      const t0 = performance.now();
      playMatchGame(learnedBlack ? learned : opp, learnedBlack ? opp : learned, t.seed, match);
      seconds += (performance.now() - t0) / 1000;
    }
    total += ((seconds / tasks.length) * spec.games) / o.workers;
  }
  return total;
}

export async function runArena(o: ArenaOptions, log: (line: string) => void = console.log): Promise<string[]> {
  const match: MatchConfig = { maxTurns: o.maxTurns, game: gameOverrides(o) };
  const written: string[] = [];
  mkdirSync(o.outDir, { recursive: true });
  for (const player of o.players) {
    const loaded = await loadArtifact(fsSource(join(o.modelsDir, player)), {
      player,
      kind: player === 'rl-bot' ? 'policy-value' : 'heuristic-weights',
      sizeCapBytes: SIZE_CAP_BYTES[player],
    });
    if (!loaded.ok) throw new Error(`cannot load ${player}: ${loaded.reason} (${loaded.detail})`);
    const manifest = loaded.model.manifest;

    const plans = matchupPlan(player, o);
    const estimate = await estimateWallClock(plans, match, o);
    log(`${player}: estimated wall-clock time ${(estimate / 60).toFixed(1)} min for ${plans.reduce((s, p) => s + p.games, 0)} games on ${o.workers} workers`);

    // Latency runs alone, before the pool starts, so that it is not disturbed by the games.
    const latency = o.skipLatency
      ? null
      : (
          await runLatencyBenchmark({
            modelsDir: o.modelsDir,
            players: [player],
            ...(o.latencyBudgetMs !== undefined ? { budgetMs: o.latencyBudgetMs } : {}),
            ...(o.repetitions !== undefined ? { repetitions: o.repetitions } : {}),
          })
        ).players[0] ?? null;

    const pool = createArenaPool(o.workers, match, { modelsDir: o.modelsDir });
    const results: MatchupResult[] = [];
    try {
      for (const spec of plans) {
        const r = await runMatchup(pool, spec);
        results.push(r);
        log(`${player} vs ${spec.opponent}: ${r.stats.wins}-${r.stats.losses}-${r.stats.draws}, win rate ${(r.stats.winRate * 100).toFixed(1)}%`);
      }
    } finally {
      await pool.close();
    }

    const report = buildReport({
      player,
      modelSha256: manifest.sha256,
      progress: manifest.progress,
      referenceMachine: referenceMachine(),
      board: { size: o.boardSize, maxTurns: o.maxTurns },
      seed: o.seed,
      latency,
      matchups: results,
    });
    const jsonFile = join(o.outDir, `${player}.json`);
    const mdFile = join(o.outDir, `${player}.md`);
    writeFileSync(jsonFile, serializeReport(report), 'utf8');
    writeFileSync(mdFile, renderMarkdown(report), 'utf8');
    written.push(jsonFile, mdFile);
    log(`${player}: wrote ${jsonFile}`);
  }
  return written;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  runArena(parseArenaArgs(process.argv.slice(2))).then(
    () => process.exit(0),
    (e: unknown) => {
      console.error(`arena: ${(e as Error).message}`);
      process.exit(1);
    },
  );
}
