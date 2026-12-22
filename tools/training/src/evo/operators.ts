/**
 * Evolution operators (design section 5). All functions are pure given the generator.
 */
import { Mulberry32, deriveSeed } from '@go-life/learned';
import type { EvoConfig } from './config';

/** Stream tag for the breeding generator: `deriveSeed(seed, generation, BREED)`. */
export const BREED = 0x42524544;
/** Stream tag for the initial population generator. */
export const INIT = 0x494e4954;

/** Initial population noise standard deviation. */
export const INITIAL_SIGMA = 0.3;

/** Indices of `own_count` and `enemy_count` in `FEATURE_TABLE`. */
const OWN_COUNT = 0;
const ENEMY_COUNT = 1;

export interface Individual {
  weights: Float32Array;
  fitness: number;
}

type Rng = Pick<Mulberry32, 'next'>;

/**
 * Pick `k` indices uniformly with replacement and return the one with the highest fitness.
 * Ties go to the lower index.
 */
export function tournamentSelect(fitness: number[], k: number, rng: Rng): number {
  const n = fitness.length;
  if (n === 0) throw new RangeError('empty population');
  let best = -1;
  for (let i = 0; i < Math.max(1, k); i++) {
    const idx = Math.min(n - 1, Math.floor(rng.next() * n));
    if (best < 0 || fitness[idx]! > fitness[best]! || (fitness[idx] === fitness[best] && idx < best)) {
      best = idx;
    }
  }
  return best;
}

/** Each gene is copied from `a` or `b` with equal probability. */
export function uniformCrossover(a: Float32Array, b: Float32Array, rng: Rng): Float32Array {
  if (a.length !== b.length) throw new RangeError('parents differ in length');
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = rng.next() < 0.5 ? a[i]! : b[i]!;
  return out;
}

/** Standard normal sample by Box-Muller (one value per call, two uniforms). */
export function gaussian(rng: Rng): number {
  const u1 = 1 - rng.next(); // in (0, 1]
  const u2 = rng.next();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/** Adds `N(0, sigma)` to each gene with probability `rate`. Result is Float32 and finite. */
export function gaussianMutate(w: Float32Array, rate: number, sigma: number, rng: Rng): Float32Array {
  const out = new Float32Array(w.length);
  for (let i = 0; i < w.length; i++) {
    let g = w[i]!;
    if (rng.next() < rate) g = g + sigma * gaussian(rng);
    const r = Math.fround(g);
    out[i] = Number.isFinite(r) ? r : w[i]!;
  }
  return out;
}

/**
 * Breed the next population: copy the `eliteCount` best unchanged (ties by lower index), then
 * fill with tournament-selected parents, crossover with probability `crossoverRate`, mutation.
 * The mutation step decays by `sigmaDecay` per generation.
 */
export function nextGeneration(
  pop: Individual[],
  cfg: EvoConfig,
  generation: number,
  seed: number,
): Float32Array[] {
  const rng = new Mulberry32(deriveSeed(seed, generation, BREED));
  const fitness = pop.map((p) => p.fitness);
  const order = fitness.map((_, i) => i).sort((i, j) => fitness[j]! - fitness[i]! || i - j);
  const sigma = cfg.mutationSigma * Math.pow(cfg.sigmaDecay, generation);

  const next: Float32Array[] = [];
  for (let e = 0; e < cfg.eliteCount && next.length < cfg.populationSize; e++) {
    next.push(Float32Array.from(pop[order[e]!]!.weights));
  }
  while (next.length < cfg.populationSize) {
    const a = pop[tournamentSelect(fitness, cfg.selectionTournamentSize, rng)]!.weights;
    const b = pop[tournamentSelect(fitness, cfg.selectionTournamentSize, rng)]!.weights;
    const child = rng.next() < cfg.crossoverRate ? uniformCrossover(a, b, rng) : Float32Array.from(a);
    next.push(gaussianMutate(child, cfg.mutationRate, sigma, rng));
  }
  return next;
}

/** The Bob-style prior: `own_count` +1, `enemy_count` -0.8, everything else 0. */
export function bobPrior(featureCount: number): Float32Array {
  const w = new Float32Array(featureCount);
  w[OWN_COUNT] = 1;
  w[ENEMY_COUNT] = -0.8;
  return w;
}

/**
 * Individual 0 is the prior; the rest are the prior plus `N(0, 0.3)` noise.
 */
export function initialPopulation(cfg: Pick<EvoConfig, 'seed' | 'featureCount' | 'populationSize'>): Float32Array[] {
  const rng = new Mulberry32(deriveSeed(cfg.seed, 0, INIT));
  const prior = bobPrior(cfg.featureCount);
  const pop: Float32Array[] = [prior];
  for (let i = 1; i < cfg.populationSize; i++) {
    const w = new Float32Array(cfg.featureCount);
    for (let j = 0; j < w.length; j++) w[j] = Math.fround(prior[j]! + INITIAL_SIGMA * gaussian(rng));
    pop.push(w);
  }
  return pop;
}
