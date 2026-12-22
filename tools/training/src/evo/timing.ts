/**
 * Rough timing of fitness evaluation on 19x19 with the default config.
 * Run: npx tsx src/evo/timing.ts [sigma]
 *
 * The population is the Bob-style prior plus N(0, sigma) noise (default 0.05), which plays full-length
 * games like an evolved population does. The default initial noise (0.3) makes many individuals pass
 * early, which is much cheaper.
 */
import { Mulberry32 } from '@go-life/learned';
import { defaultEvoConfig } from './config';
import { computeFitness } from './fitness';
import { bobPrior, gaussian } from './operators';
import { createEvoPool } from './pool';
import { buildSchedule } from './schedule';

const sigma = Number(process.argv[2] ?? 0.05);
const cfg = defaultEvoConfig();
const rng = new Mulberry32(1);
const prior = bobPrior(cfg.featureCount);
const pop = Array.from({ length: cfg.populationSize }, () =>
  Float32Array.from(prior, (v) => Math.fround(v + sigma * gaussian(rng))),
);
const specs = buildSchedule(cfg, 0);
const pool = createEvoPool(cfg.workers, {
  maxTurns: cfg.maxTurns,
  featureCount: cfg.featureCount,
  maxCandidates: cfg.maxCandidates,
});
const t = performance.now();
const results = await pool.play(specs, pop);
const sec = (performance.now() - t) / 1000;
await pool.close();
computeFitness(specs, results, cfg.populationSize);
const plies = results.reduce((a, r) => a + r.plies, 0) / results.length;
console.log(
  JSON.stringify({
    sigma,
    workers: cfg.workers,
    games: specs.length,
    gamesPerIndividual: cfg.tournamentRounds + cfg.anchorGames,
    avgPlies: Math.round(plies),
    generationSeconds: Math.round(sec * 10) / 10,
    cpuSecondsPerGame: Math.round(((sec * cfg.workers) / specs.length) * 100) / 100,
  }),
);
