import { describe, expect, it } from 'vitest';
import { Mulberry32 } from '@go-life/learned';
import { EvoConfigError, defaultEvoConfig, validateEvoConfig } from './config';
import {
  bobPrior,
  gaussianMutate,
  initialPopulation,
  nextGeneration,
  tournamentSelect,
  uniformCrossover,
} from './operators';

describe('evo config', () => {
  it('accepts defaults', () => {
    expect(validateEvoConfig({})).toEqual(defaultEvoConfig());
  });

  it.each([
    ['populationSize', 5],
    ['featureCount', 19],
    ['eliteCount', 64],
    ['mutationRate', 1.5],
    ['budgetSeconds', 0],
    ['bogus', 1],
  ])('names invalid field %s', (field, value) => {
    try {
      validateEvoConfig({ [field]: value });
      throw new Error('expected failure');
    } catch (e) {
      expect(e).toBeInstanceOf(EvoConfigError);
      expect((e as EvoConfigError).field).toBe(field);
      expect((e as Error).message).toContain(field);
    }
  });
});

describe('evo operators', () => {
  it('tournamentSelect breaks ties by lower index', () => {
    expect(tournamentSelect([1, 1, 1], 20, new Mulberry32(3))).toBe(0);
  });

  it('crossover takes every gene from a parent', () => {
    const a = new Float32Array([1, 2, 3, 4, 5]);
    const b = new Float32Array([-1, -2, -3, -4, -5]);
    const c = uniformCrossover(a, b, new Mulberry32(5));
    c.forEach((g, i) => expect([a[i], b[i]]).toContain(g));
  });

  it('mutation keeps length, finiteness and Float32 values', () => {
    const w = new Float32Array(40).fill(0.5);
    const m = gaussianMutate(w, 1, 0.3, new Mulberry32(9));
    expect(m.length).toBe(40);
    for (const g of m) {
      expect(Number.isFinite(g)).toBe(true);
      expect(Math.fround(g)).toBe(g);
    }
    expect(gaussianMutate(w, 0, 0.3, new Mulberry32(9))).toEqual(w);
  });

  it('initial population starts with the Bob prior', () => {
    const cfg = { seed: 4, featureCount: 24, populationSize: 8 };
    const pop = initialPopulation(cfg);
    expect(pop).toHaveLength(8);
    expect(pop[0]).toEqual(bobPrior(24));
    expect(initialPopulation(cfg)).toEqual(pop);
  });

  it('nextGeneration keeps elites and the population size', () => {
    const cfg = validateEvoConfig({ populationSize: 6, eliteCount: 2, featureCount: 20, workers: 1 });
    const pop = initialPopulation(cfg).map((weights, i) => ({ weights, fitness: i === 3 ? 9 : i }));
    const next = nextGeneration(pop, cfg, 0, cfg.seed);
    expect(next).toHaveLength(6);
    expect(next[0]).toEqual(pop[3]!.weights);
    expect(next[1]).toEqual(pop[5]!.weights);
    expect(nextGeneration(pop, cfg, 0, cfg.seed)).toEqual(next);
  });
});
