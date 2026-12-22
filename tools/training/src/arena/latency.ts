/**
 * Latency benchmark of the Arena (Requirements 14.5 to 14.8, 15.12).
 *
 * Times one move of each Learned_Player on 19x19 positions from the early, middle and late game with the
 * model loaded, and reports the median and the 95th percentile. The positions come from the committed
 * fixture `fixtures/latency-positions.json`, which stores the action lists of seeded Bob-versus-Proliferator
 * games plus the ply of each position, so every position is rebuilt through the Engine.
 *
 *   tsx src/arena/latency.ts [--models-dir <dir>] [--fixture-models] [--players rl-bot,evo-bot]
 *                            [--latency-budget <ms, at most 300>] [--repetitions 20] [--out <file>]
 *   tsx src/arena/latency.ts --generate      (rewrites the positions fixture)
 */
import { cpus, platform, release, tmpdir } from 'node:os';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { DEFAULT_CONFIG, applyAction, newGame } from '@go-life/engine';
import type { Action, GameState } from '@go-life/engine';
import {
  LATENCY_BUDGET_MS,
  MAX_LATENCY_BUDGET_MS,
  deriveSeed,
  exportArtifact,
  fsSource,
  makeFixtureNetwork,
  makeFixtureWeights,
} from '@go-life/learned';
import type { LearnedPlayerId } from '@go-life/learned';
import { createAgent } from './agents';
import type { Agent } from './agents';

export type LatencyPhase = 'early' | 'middle' | 'late';
export const LATENCY_PHASES: readonly LatencyPhase[] = ['early', 'middle', 'late'];

/** Positions per phase (30 in total). */
export const POSITIONS_PER_PHASE = 10;
/** Timed calls per position. */
export const DEFAULT_REPETITIONS = 20;
/** Untimed calls before the measurement starts. */
export const WARMUP_CALLS = 3;

export interface LatencyFixture {
  version: 1;
  /** Seeded games; `actions` replayed from `newGame(DEFAULT_CONFIG)` give every position. */
  games: Array<{ seed: number; actions: Action[] }>;
  positions: Array<{ phase: LatencyPhase; game: number; ply: number }>;
}

const HERE = dirname(fileURLToPath(import.meta.url));
export const LATENCY_FIXTURE_FILE = join(HERE, '..', '..', 'fixtures', 'latency-positions.json');

/** Master seed of the position games. */
export const LATENCY_GAMES_SEED = 20240612;
const GAME_COUNT = 5;
/** Per phase and game: plies of the positions (two per phase and game, 5 games give 10 per phase). */
const PHASE_PLIES: Record<LatencyPhase, readonly number[]> = {
  early: [1, 3],
  middle: [56, 64],
  late: [160, 220],
};
const GAME_MAX_PLIES = 230;
const MAX_ATTEMPTS = 40;

// ---------------------------------------------------------------------------
// Statistics and settings

/** Percentile with linear interpolation between ranks, `q` in [0, 1]. */
export function percentile(values: readonly number[], q: number): number {
  if (values.length === 0) throw new Error('percentile of an empty list');
  const s = [...values].sort((a, b) => a - b);
  const pos = (s.length - 1) * Math.min(1, Math.max(0, q));
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo]! + (s[hi]! - s[lo]!) * (pos - lo);
}

/** The budget to use: the default, or `requested` when it is in (0, MAX_LATENCY_BUDGET_MS]. Throws otherwise. */
export function resolveLatencyBudget(requested?: number): number {
  if (requested === undefined) return LATENCY_BUDGET_MS;
  if (!Number.isFinite(requested) || requested <= 0 || requested > MAX_LATENCY_BUDGET_MS) {
    throw new Error(`--latency-budget must be a number in (0, ${MAX_LATENCY_BUDGET_MS}] ms, got ${requested}`);
  }
  return requested;
}

export interface ReferenceMachine {
  cpu: string;
  logicalCores: number;
  node: string;
  os: string;
}

export function referenceMachine(): ReferenceMachine {
  const c = cpus();
  return {
    cpu: c[0]?.model.trim() ?? 'unknown',
    logicalCores: c.length,
    node: process.version,
    os: `${platform()} ${release()}`,
  };
}

// ---------------------------------------------------------------------------
// Positions

function replay(actions: readonly Action[], ply: number): GameState {
  let state = newGame({ ...DEFAULT_CONFIG });
  for (let i = 0; i < ply; i++) {
    const r = applyAction(state, actions[i]!);
    if (!r.ok) throw new Error(`latency fixture: replay rejected action ${i} (${r.reason})`);
    state = r.state;
  }
  return state;
}

/** The 30 benchmark positions of a fixture, rebuilt through the Engine. */
export function buildLatencyPositions(fixture: LatencyFixture): Array<{ phase: LatencyPhase; state: GameState }> {
  return fixture.positions.map((p) => {
    const game = fixture.games[p.game];
    if (!game || p.ply > game.actions.length) throw new Error('latency fixture: position outside its game');
    return { phase: p.phase, state: replay(game.actions, p.ply) };
  });
}

export function loadLatencyFixture(file: string = LATENCY_FIXTURE_FILE): LatencyFixture {
  return JSON.parse(readFileSync(file, 'utf8')) as LatencyFixture;
}

/** Plays Bob against Proliferator on 19x19 until `GAME_MAX_PLIES`; returns the actions, or null if the game ended early. */
async function playPositionGame(seed: number): Promise<Action[] | null> {
  const bob = await createAgent('do-better-bob');
  const pro = await createAgent('proliferator');
  let state = newGame({ ...DEFAULT_CONFIG });
  const actions: Action[] = [];
  while (state.status === 'playing' && actions.length < GAME_MAX_PLIES) {
    const side = state.toMove;
    const agent = side === 'black' ? bob : pro;
    const action = agent(state, deriveSeed(seed, side === 'black' ? 0 : 1, state.turnNumber));
    const r = applyAction(state, action);
    if (!r.ok) throw new Error(`latency fixture: Engine rejected a ${side} action (${r.reason})`);
    state = r.state;
    actions.push(action);
  }
  return actions.length >= Math.max(...PHASE_PLIES.late) ? actions : null;
}

/** Builds the fixture from fixed seeds. Games that end before the late positions are replaced by the next seed. */
export async function generateLatencyFixture(): Promise<LatencyFixture> {
  const games: LatencyFixture['games'] = [];
  for (let g = 0; g < GAME_COUNT; g++) {
    let found: { seed: number; actions: Action[] } | undefined;
    for (let attempt = 0; attempt < MAX_ATTEMPTS && !found; attempt++) {
      const seed = deriveSeed(LATENCY_GAMES_SEED, g, attempt);
      const actions = await playPositionGame(seed);
      if (actions) found = { seed, actions };
    }
    if (!found) throw new Error(`latency fixture: no game of ${GAME_COUNT} reached ply ${Math.max(...PHASE_PLIES.late)}`);
    games.push(found);
  }
  const positions: LatencyFixture['positions'] = [];
  for (const phase of LATENCY_PHASES) {
    for (let g = 0; g < GAME_COUNT; g++) {
      for (const ply of PHASE_PLIES[phase]) positions.push({ phase, game: g, ply });
    }
  }
  return { version: 1, games, positions };
}

// ---------------------------------------------------------------------------
// Measurement

export interface LatencyStats {
  samples: number;
  medianMs: number;
  p95Ms: number;
}

export interface PlayerLatency extends LatencyStats {
  player: LearnedPlayerId;
  budgetMs: number;
  /** True when the 95th percentile exceeds the budget (Requirement 14.7). */
  overBudget: boolean;
  byPhase: Record<LatencyPhase, LatencyStats>;
}

export interface LatencyReport {
  referenceMachine: ReferenceMachine;
  budgetMs: number;
  repetitions: number;
  positions: number;
  players: PlayerLatency[];
}

function stats(values: number[]): LatencyStats {
  return { samples: values.length, medianMs: percentile(values, 0.5), p95Ms: percentile(values, 0.95) };
}

/** Times `agent` on every position, `repetitions` times each, after an untimed warm-up. */
export function measureAgentLatency(
  player: LearnedPlayerId,
  agent: Agent,
  positions: ReadonlyArray<{ phase: LatencyPhase; state: GameState }>,
  opts: { budgetMs: number; repetitions: number; now?: () => number },
): PlayerLatency {
  const now = opts.now ?? ((): number => performance.now());
  const first = positions[0];
  if (!first) throw new Error('latency benchmark needs at least one position');
  for (let i = 0; i < WARMUP_CALLS; i++) agent(first.state, deriveSeed(0x1a7, i));
  const all: number[] = [];
  const byPhase: Record<LatencyPhase, number[]> = { early: [], middle: [], late: [] };
  positions.forEach((p, idx) => {
    for (let rep = 0; rep < opts.repetitions; rep++) {
      const seed = deriveSeed(0x1a7e, idx, rep);
      const t0 = now();
      agent(p.state, seed);
      const dt = now() - t0;
      all.push(dt);
      byPhase[p.phase].push(dt);
    }
  });
  const overall = stats(all);
  const phaseStats = {} as Record<LatencyPhase, LatencyStats>;
  for (const ph of LATENCY_PHASES) phaseStats[ph] = byPhase[ph].length > 0 ? stats(byPhase[ph]) : { samples: 0, medianMs: 0, p95Ms: 0 };
  return { player, ...overall, budgetMs: opts.budgetMs, overBudget: overall.p95Ms > opts.budgetMs, byPhase: phaseStats };
}

export interface LatencyOptions {
  modelsDir?: string;
  players?: readonly LearnedPlayerId[];
  budgetMs?: number;
  repetitions?: number;
  fixtureFile?: string;
}

/** Runs the benchmark for the learned players with their artifacts loaded through the shared loader. */
export async function runLatencyBenchmark(opts: LatencyOptions = {}): Promise<LatencyReport> {
  const budgetMs = resolveLatencyBudget(opts.budgetMs);
  const repetitions = opts.repetitions ?? DEFAULT_REPETITIONS;
  if (!Number.isInteger(repetitions) || repetitions < 1) throw new Error('--repetitions must be a positive integer');
  const positions = buildLatencyPositions(loadLatencyFixture(opts.fixtureFile));
  const players: PlayerLatency[] = [];
  for (const player of opts.players ?? (['rl-bot', 'evo-bot'] as const)) {
    const agent = await createAgent(player, opts.modelsDir ? { modelsDir: opts.modelsDir } : {});
    players.push(measureAgentLatency(player, agent, positions, { budgetMs, repetitions }));
  }
  return { referenceMachine: referenceMachine(), budgetMs, repetitions, positions: positions.length, players };
}

/** Writes fixture artifacts of the largest allowed RL network (4 blocks, 32 channels) and of Evo Bot (50 weights). */
export async function writeFixtureModels(dir: string): Promise<void> {
  const net = makeFixtureNetwork({ blocks: 4, channels: 32, seed: 11 });
  const common = { supportedSizes: [9, 13, 19], seed: 1, trainedAt: '2024-01-01T00:00:00.000Z' };
  await exportArtifact(fsSource(join(dir, 'rl-bot')), {
    weights: net.weights,
    manifest: {
      ...common,
      kind: 'policy-value',
      player: 'rl-bot',
      progress: { unit: 'iteration', count: 0, trainingSeconds: 0 },
      encodingVersion: 'enc-v1',
      layers: net.layers,
      policy: { passMinTurn: 60 },
    },
  });
  await exportArtifact(fsSource(join(dir, 'evo-bot')), {
    weights: makeFixtureWeights({ L: 50, seed: 5 }),
    manifest: {
      ...common,
      kind: 'heuristic-weights',
      player: 'evo-bot',
      progress: { unit: 'generation', count: 0, trainingSeconds: 0 },
      featureSetVersion: 'feat-v1/50',
      weightCount: 50,
      search: { radius: 2, maxCandidates: 80 },
    },
  });
}

// ---------------------------------------------------------------------------
// CLI

interface CliArgs {
  generate: boolean;
  fixtureModels: boolean;
  modelsDir?: string;
  players?: LearnedPlayerId[];
  budgetMs?: number;
  repetitions?: number;
  out?: string;
}

export function parseLatencyArgs(argv: readonly string[]): CliArgs {
  const args: CliArgs = { generate: false, fixtureModels: false };
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i]!;
    if (flag === '--generate') args.generate = true;
    else if (flag === '--fixture-models') args.fixtureModels = true;
    else {
      const value = argv[++i];
      if (value === undefined) throw new Error(`option ${flag} needs a value`);
      if (flag === '--models-dir') args.modelsDir = value;
      else if (flag === '--latency-budget') args.budgetMs = resolveLatencyBudget(Number(value));
      else if (flag === '--repetitions') args.repetitions = Number(value);
      else if (flag === '--out') args.out = value;
      else if (flag === '--players') {
        args.players = value.split(',').map((p) => {
          if (p !== 'rl-bot' && p !== 'evo-bot') throw new Error(`unknown player "${p}"`);
          return p;
        });
      } else throw new Error(`unknown option ${flag}`);
    }
  }
  return args;
}

async function main(): Promise<void> {
  const args = parseLatencyArgs(process.argv.slice(2));
  if (args.generate) {
    const fixture = await generateLatencyFixture();
    writeFileSync(LATENCY_FIXTURE_FILE, `${JSON.stringify(fixture)}\n`, 'utf8');
    console.log(`Wrote ${fixture.positions.length} positions to ${LATENCY_FIXTURE_FILE}`);
    return;
  }
  let tmp: string | undefined;
  try {
    let modelsDir = args.modelsDir;
    if (args.fixtureModels) {
      tmp = mkdtempSync(join(tmpdir(), 'gl-latency-'));
      await writeFixtureModels(tmp);
      modelsDir = tmp;
    }
    const report = await runLatencyBenchmark({
      ...(modelsDir ? { modelsDir } : {}),
      ...(args.players ? { players: args.players } : {}),
      ...(args.budgetMs !== undefined ? { budgetMs: args.budgetMs } : {}),
      ...(args.repetitions !== undefined ? { repetitions: args.repetitions } : {}),
    });
    const text = `${JSON.stringify(report, null, 2)}\n`;
    if (args.out) writeFileSync(args.out, text, 'utf8');
    console.log(text);
  } finally {
    if (tmp) rmSync(tmp, { recursive: true, force: true });
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((e: unknown) => {
    console.error(`latency: ${(e as Error).message}`);
    process.exit(1);
  });
}
