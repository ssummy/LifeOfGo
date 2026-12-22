/**
 * Evolution Training_Checkpoint (design section 5, Requirements 7.14, 7.18, 16.8, 16.9).
 *
 * Layout: `<dir>/ckpt-<generation>/{checkpoint.json,DONE}` and `<dir>/LATEST` holding the directory name.
 * `DONE` holds the SHA-256 of `checkpoint.json`. A checkpoint is written to `ckpt-N.tmp`, renamed to
 * `ckpt-N`, and only then `LATEST` is replaced (write to `LATEST.tmp`, rename). A crash at any point leaves
 * `LATEST` pointing at the previous complete checkpoint. Reading never modifies any file.
 */
import { existsSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { sha256Hex } from '@go-life/learned';
import type { EvoConfig } from './config';

export const EVO_CKPT_FORMAT = 'evo-ckpt-v1';
/** Bumped when the evolution code changes in a way that alters results. */
export const EVO_CODE_VERSION = 'evo-1';
export const KEEP_CHECKPOINTS = 2;

export interface CheckpointIndividual {
  weights: number[];
  fitness: number;
}

export interface EvoCheckpoint {
  format: typeof EVO_CKPT_FORMAT;
  codeVersion: string;
  /** Last evaluated generation (its population and fitness are stored). */
  generation: number;
  /** Cumulative training seconds over all runs. */
  elapsedSeconds: number;
  seed: number;
  /** Generators are derived per use from the seed and the generation, so this is all the generator state. */
  rngState: { seed: number; generation: number };
  config: EvoConfig;
  population: CheckpointIndividual[];
  best: { index: number; fitness: number; weights: number[] };
}

export class EvoCheckpointError extends Error {
  constructor(message: string) {
    super(`checkpoint problem: ${message}`);
    this.name = 'EvoCheckpointError';
  }
}

const ckptName = (generation: number): string => `ckpt-${generation}`;

/** Writes a checkpoint atomically and prunes all but the newest `KEEP_CHECKPOINTS`. */
export function writeCheckpoint(dir: string, ckpt: EvoCheckpoint): string {
  mkdirSync(dir, { recursive: true });
  const name = ckptName(ckpt.generation);
  const tmp = join(dir, `${name}.tmp`);
  const final = join(dir, name);
  rmSync(tmp, { recursive: true, force: true });
  mkdirSync(tmp);
  const json = JSON.stringify(ckpt);
  writeFileSync(join(tmp, 'checkpoint.json'), json);
  writeFileSync(join(tmp, 'DONE'), sha256Hex(Buffer.from(json, 'utf8')));
  rmSync(final, { recursive: true, force: true });
  renameSync(tmp, final);
  const latestTmp = join(dir, 'LATEST.tmp');
  writeFileSync(latestTmp, name);
  renameSync(latestTmp, join(dir, 'LATEST'));

  const old = readdirSync(dir)
    .map((n) => /^ckpt-(\d+)$/.exec(n))
    .filter((m): m is RegExpExecArray => m !== null)
    .map((m) => Number(m[1]))
    .sort((a, b) => b - a)
    .slice(KEEP_CHECKPOINTS);
  for (const g of old) rmSync(join(dir, ckptName(g)), { recursive: true, force: true });
  return final;
}

/** True when the directory holds a `LATEST` file or any `ckpt-*` directory. */
export function hasCheckpoint(dir: string): boolean {
  if (!existsSync(dir)) return false;
  return readdirSync(dir).some((n) => n === 'LATEST' || /^ckpt-\d+$/.test(n));
}

function isFiniteArray(a: unknown, len: number): a is number[] {
  return Array.isArray(a) && a.length === len && a.every((v) => typeof v === 'number' && Number.isFinite(v));
}

/**
 * Reads and verifies the checkpoint named by `LATEST`. Returns `null` when the directory has no
 * checkpoint at all. Throws `EvoCheckpointError` naming the problem otherwise. Never writes.
 */
export function readLatestCheckpoint(dir: string): EvoCheckpoint | null {
  if (!hasCheckpoint(dir)) return null;
  const latestPath = join(dir, 'LATEST');
  if (!existsSync(latestPath)) throw new EvoCheckpointError('LATEST is missing');
  const name = readFileSync(latestPath, 'utf8').trim();
  if (!/^ckpt-\d+$/.test(name)) throw new EvoCheckpointError(`LATEST names an invalid checkpoint "${name}"`);
  const base = join(dir, name);
  const jsonPath = join(base, 'checkpoint.json');
  const donePath = join(base, 'DONE');
  if (!existsSync(base)) throw new EvoCheckpointError(`${name} is missing`);
  if (!existsSync(donePath)) throw new EvoCheckpointError(`${name} is incomplete (no DONE marker)`);
  if (!existsSync(jsonPath)) throw new EvoCheckpointError(`${name} is incomplete (no checkpoint.json)`);
  const raw = readFileSync(jsonPath);
  if (sha256Hex(new Uint8Array(raw)) !== readFileSync(donePath, 'utf8').trim()) {
    throw new EvoCheckpointError(`${name} is corrupt (checksum does not match DONE)`);
  }
  let c: EvoCheckpoint;
  try {
    c = JSON.parse(raw.toString('utf8')) as EvoCheckpoint;
  } catch {
    throw new EvoCheckpointError(`${name} is corrupt (not valid JSON)`);
  }
  if (c === null || typeof c !== 'object') throw new EvoCheckpointError(`${name} is corrupt (not an object)`);
  if (c.format !== EVO_CKPT_FORMAT) {
    throw new EvoCheckpointError(`${name} has incompatible format "${String(c.format)}", expected ${EVO_CKPT_FORMAT}`);
  }
  if (c.codeVersion !== EVO_CODE_VERSION) {
    throw new EvoCheckpointError(
      `${name} was written by code version "${String(c.codeVersion)}", expected ${EVO_CODE_VERSION}`,
    );
  }
  const n = c.config?.populationSize;
  const len = c.config?.featureCount;
  if (!Number.isInteger(n) || !Number.isInteger(len) || !Array.isArray(c.population) || c.population.length !== n) {
    throw new EvoCheckpointError(`${name} has a malformed population`);
  }
  for (const p of c.population) {
    if (!isFiniteArray(p?.weights, len) || typeof p.fitness !== 'number' || !Number.isFinite(p.fitness)) {
      throw new EvoCheckpointError(`${name} has a malformed individual`);
    }
  }
  if (!Number.isInteger(c.generation) || c.generation < 0 || typeof c.elapsedSeconds !== 'number' || !(c.elapsedSeconds >= 0)) {
    throw new EvoCheckpointError(`${name} has a malformed generation counter or elapsed time`);
  }
  if (!Number.isInteger(c.seed) || !isFiniteArray(c.best?.weights, len) || !Number.isInteger(c.best.index)) {
    throw new EvoCheckpointError(`${name} has a malformed best individual`);
  }
  return c;
}
