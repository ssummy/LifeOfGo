/**
 * Opening_Generator (design section 9, Requirement 22).
 *
 * Plays seeded Proliferator-versus-Proliferator games (optionally Bob-versus-Proliferator) on the TypeScript
 * Engine and stores the accepted actions up to a drawn ply. Slot `k` targets Black to move when `k` is even and
 * White to move when `k` is odd. The result is a pure function of the configuration, so the library does not
 * depend on the worker count.
 */
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { mkdir, rename, rm, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';
import { DEFAULT_CONFIG, applyAction, newGame } from '@go-life/engine';
import type { Action, GameConfig, Team } from '@go-life/engine';
import { Mulberry32, deriveSeed } from '@go-life/learned';
import { bobBestAction } from '../../../../packages/client/src/ai/bob';
import { proliferatorBestAction } from '../../../../packages/client/src/ai/proliferator';
import { createRng } from '../../../../packages/client/src/ai/search';
import { OPENING_FORMAT, computeBodySha256, countPositions, serializeLibrary } from './format';
import type { OpeningAgents, OpeningLibrary, OpeningPosition } from './format';

export const OPENING_GENERATOR_VERSION = 1;
/** Attempts (games) per slot before the generator gives up. */
export const MAX_ATTEMPTS_PER_SLOT = 50;
/** Slots per work item handed to a worker. */
const SLOTS_PER_CHUNK = 16;

const HERE = dirname(fileURLToPath(import.meta.url));
const AI_SRC = join(HERE, '..', '..', '..', '..', 'packages', 'client', 'src', 'ai');

/** Generator parameters. Everything except `engineVersion` is written to the header. */
export interface GeneratorConfig {
  librarySeed: number;
  boardSize: 9 | 13 | 19;
  perSide: number;
  plyRange: [number, number];
  postActivationShare: number;
  bobMixShare: number;
  /** Hash of the engine sources, equal to `fixtures/golden/meta.json` `engineVersion`. */
  engineVersion: string;
}

export const DEFAULT_GENERATOR_CONFIG = {
  boardSize: 19,
  perSide: 2000,
  plyRange: [20, 120],
  postActivationShare: 0.5,
  bobMixShare: 0,
} as const;

/** Hash over the Bob and Proliferator sources (informational). */
export function computeAgentVersion(): string {
  const h = createHash('sha256');
  for (const n of ['bob.ts', 'proliferator.ts']) {
    h.update(`${n}\n${readFileSync(join(AI_SRC, n), 'utf8').replace(/\r\n/g, '\n')}\n`);
  }
  return h.digest('hex');
}

/** Throws an `Error` naming the first invalid field. */
export function validateGeneratorConfig(c: GeneratorConfig): void {
  const isInt = (v: unknown): v is number => typeof v === 'number' && Number.isSafeInteger(v);
  if (!isInt(c.librarySeed) || c.librarySeed < 0) throw new Error('librarySeed must be a non-negative integer');
  if (c.boardSize !== 9 && c.boardSize !== 13 && c.boardSize !== 19) throw new Error('boardSize must be 9, 13 or 19');
  if (!isInt(c.perSide) || c.perSide < 1) throw new Error('perSide must be a positive integer');
  const [lo, hi] = c.plyRange;
  if (!isInt(lo) || !isInt(hi) || lo < 1) throw new Error('plyRange must be two integers with a minimum of at least 1');
  if (lo >= hi) throw new Error('plyRange minimum must be below its maximum');
  for (const k of ['postActivationShare', 'bobMixShare'] as const) {
    if (typeof c[k] !== 'number' || !(c[k] >= 0 && c[k] <= 1)) throw new Error(`${k} must be a number in [0, 1]`);
  }
}

/** Game configuration of the library: the Engine `DEFAULT_CONFIG` with the library board size. */
export function libraryGameConfig(boardSize: number): GameConfig {
  return { ...DEFAULT_CONFIG, size: boardSize as GameConfig['size'] };
}

/** Eligible plies in `[lo, hi]` with the given parity, as `[first, count]`. */
function parityRange(lo: number, hi: number, parity: number): [number, number] {
  if (lo > hi) return [lo, 0];
  const first = lo + (lo % 2 !== parity ? 1 : 0);
  return first > hi ? [first, 0] : [first, Math.floor((hi - first) / 2) + 1];
}

/**
 * Draws the stored ply. With probability `postActivationShare` the ply lies above the activation turn,
 * otherwise at or below it. An interval without an eligible ply falls back to the other one.
 * `u0` and `u1` are the two draws; only plies of the wanted parity (side to move) are eligible.
 */
export function drawPly(
  plyRange: readonly [number, number],
  activationTurn: number,
  postActivationShare: number,
  parity: number,
  u0: number,
  u1: number,
): number {
  const [min, max] = plyRange;
  const post = parityRange(Math.max(min, activationTurn + 1), max, parity);
  const pre = parityRange(min, Math.min(max, activationTurn), parity);
  let [first, count] = u0 < postActivationShare ? post : pre;
  if (count === 0) [first, count] = u0 < postActivationShare ? pre : post;
  if (count === 0) throw new Error('plyRange holds no ply for the requested side to move');
  return first + 2 * Math.min(count - 1, Math.floor(u1 * count));
}

/** Generates the position of one slot. Throws when 50 attempts all end before the drawn ply. */
export function generateSlot(cfg: GeneratorConfig, slot: number): OpeningPosition {
  const gameConfig = libraryGameConfig(cfg.boardSize);
  const target: Team = slot % 2 === 0 ? 'black' : 'white';
  const initial = newGame(gameConfig);
  const parity = initial.toMove === target ? 0 : 1;
  const activation = DEFAULT_CONFIG.lifeActivationTurn;

  for (let attempt = 0; attempt < MAX_ATTEMPTS_PER_SLOT; attempt++) {
    const gameSeed = deriveSeed(cfg.librarySeed, slot, attempt);
    const plan = new Mulberry32(deriveSeed(gameSeed, 1));
    const u0 = plan.next();
    const u1 = plan.next();
    const uMix = plan.next();
    const uColor = plan.next();
    const ply = drawPly(cfg.plyRange, activation, cfg.postActivationShare, parity, u0, u1);
    const agents: OpeningAgents = uMix < cfg.bobMixShare ? 'bob-proliferator' : 'proliferator-proliferator';
    const bobColor: Team = uColor < 0.5 ? 'black' : 'white';

    let state = initial;
    const moves: number[] = [];
    while (moves.length < ply && state.status === 'playing') {
      const seed = deriveSeed(gameSeed, 2, moves.length);
      const useBob = agents === 'bob-proliferator' && state.toMove === bobColor;
      const action: Action = useBob
        ? bobBestAction(state, { rng: createRng(seed) })
        : proliferatorBestAction(state, { rng: createRng(seed) });
      const r = applyAction(state, action);
      if (!r.ok) throw new Error(`slot ${slot}: Engine rejected an agent action (${r.reason})`);
      state = r.state;
      moves.push(action.type === 'place' ? action.point : -1);
    }
    if (state.status !== 'playing' || moves.length < ply) continue; // ended early: discard (22.8)
    if (state.toMove !== target) throw new Error(`slot ${slot}: side to move after ${ply} plies is not ${target}`);
    return { toMove: target, ply, agents, gameSeed, moves };
  }
  throw new Error(`slot ${slot}: no game reached the drawn ply within ${MAX_ATTEMPTS_PER_SLOT} attempts`);
}

export interface GenerateOptions {
  /** Worker threads, at least 1. */
  workers: number;
  /** Called after each finished chunk with the number of finished slots. */
  onProgress?: (doneSlots: number, totalSlots: number) => void;
}

/** Messages of the worker. */
export type GenWorkerRequest = { first: number; count: number };
export type GenWorkerReply =
  | { ok: true; first: number; positions: OpeningPosition[] }
  | { ok: false; first: number; error: string };

/** Generates all positions in slot order using a `worker_threads` pool. */
export async function generatePositions(cfg: GeneratorConfig, opts: GenerateOptions): Promise<OpeningPosition[]> {
  validateGeneratorConfig(cfg);
  if (!Number.isInteger(opts.workers) || opts.workers < 1) throw new Error('workers must be a positive integer');
  const total = 2 * cfg.perSide;
  const chunks: GenWorkerRequest[] = [];
  for (let first = 0; first < total; first += SLOTS_PER_CHUNK) {
    chunks.push({ first, count: Math.min(SLOTS_PER_CHUNK, total - first) });
  }
  const results: OpeningPosition[][] = new Array(chunks.length);
  const count = Math.min(opts.workers, chunks.length);
  let next = 0;
  let done = 0;
  let doneSlots = 0;

  await new Promise<void>((resolve, reject) => {
    const workers: Worker[] = [];
    let settled = false;
    const finish = (err?: Error): void => {
      if (settled) return;
      settled = true;
      void Promise.all(workers.map((w) => w.terminate())).then(() => (err ? reject(err) : resolve()));
    };
    const dispatch = (w: Worker): void => {
      if (next < chunks.length) w.postMessage(chunks[next++]! satisfies GenWorkerRequest);
    };
    for (let i = 0; i < count; i++) {
      const w = new Worker(new URL('./generateWorker.ts', import.meta.url), {
        workerData: cfg,
        execArgv: ['--import', 'tsx'],
      });
      workers.push(w);
      w.on('message', (m: GenWorkerReply) => {
        if (!m.ok) return finish(new Error(m.error));
        results[m.first / SLOTS_PER_CHUNK] = m.positions;
        doneSlots += m.positions.length;
        opts.onProgress?.(doneSlots, total);
        if (++done === chunks.length) return finish();
        dispatch(w);
      });
      w.on('error', (e) => finish(e));
      w.on('exit', (code) => {
        if (!settled && code !== 0) finish(new Error(`opening worker exited with code ${code}`));
      });
      dispatch(w);
    }
  });
  return results.flat();
}

/** Builds the complete library object (header and positions in slot order). */
export async function generateLibrary(cfg: GeneratorConfig, opts: GenerateOptions): Promise<OpeningLibrary> {
  const positions = await generatePositions(cfg, opts);
  return {
    header: {
      format: OPENING_FORMAT,
      generatorVersion: OPENING_GENERATOR_VERSION,
      engineVersion: cfg.engineVersion,
      agentVersion: computeAgentVersion(),
      librarySeed: cfg.librarySeed,
      boardSize: cfg.boardSize,
      gameConfig: libraryGameConfig(cfg.boardSize),
      plyRange: [cfg.plyRange[0], cfg.plyRange[1]],
      postActivationShare: cfg.postActivationShare,
      bobMixShare: cfg.bobMixShare,
      perSide: cfg.perSide,
      counts: countPositions(positions),
      bodySha256: computeBodySha256(positions),
    },
    positions,
  };
}

/** Writes `text` to a temporary file next to `path`, then renames it over `path`. */
export async function writeFileAtomic(path: string, text: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  const tmp = `${path}.${process.pid}.tmp`;
  try {
    await writeFile(tmp, text, 'utf8');
    await rename(tmp, path);
  } catch (e) {
    await rm(tmp, { force: true });
    throw e;
  }
}

/** Generates a library and writes it atomically. Returns the library. */
export async function writeLibrary(path: string, cfg: GeneratorConfig, opts: GenerateOptions): Promise<OpeningLibrary> {
  const lib = await generateLibrary(cfg, opts);
  await writeFileAtomic(path, serializeLibrary(lib));
  return lib;
}
