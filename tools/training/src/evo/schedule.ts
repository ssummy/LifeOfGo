/**
 * Fitness schedule (design section 5). `buildSchedule` is a pure function of the config and the
 * generation, so fitness values do not depend on the worker count (Requirement 7.9).
 */
import { Mulberry32, deriveSeed } from '@go-life/learned';
import type { EvoConfig } from './config';

/** A side of a scheduled game: a population index, or the Bob anchor. */
export type SideId = number | 'bob';

export interface GameSpec {
  /** Position in the schedule. */
  index: number;
  blackId: SideId;
  whiteId: SideId;
  /** `deriveSeed(seed, generation, index)`. */
  seed: number;
}

export type ScheduleConfig = Pick<EvoConfig, 'seed' | 'populationSize' | 'tournamentRounds' | 'anchorGames'>;

/**
 * Score (win 1, draw 0.5, loss 0) of individual `idx` in a scheduled game, or `null` when it did not play.
 */
export function sideScoreFor(spec: GameSpec, idx: number, winner: 'black' | 'white' | 'draw'): number | null {
  const side = spec.blackId === idx ? 'black' : spec.whiteId === idx ? 'white' : null;
  if (side === null) return null;
  return winner === 'draw' ? 0.5 : winner === side ? 1 : 0;
}

/**
 * Tournament round `r`: shuffle the individual indices with `Mulberry32(deriveSeed(seed, generation, r))`,
 * pair neighbors, and the first of each pair plays Black. Then `anchorGames` games per individual against
 * Bob with alternating colors (the individual is Black in even games).
 */
export function buildSchedule(config: ScheduleConfig, generation: number): GameSpec[] {
  const n = config.populationSize;
  const specs: GameSpec[] = [];
  const add = (blackId: SideId, whiteId: SideId): void => {
    const index = specs.length;
    specs.push({ index, blackId, whiteId, seed: deriveSeed(config.seed, generation, index) });
  };

  for (let r = 0; r < config.tournamentRounds; r++) {
    const rng = new Mulberry32(deriveSeed(config.seed, generation, r));
    const order = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) {
      const j = Math.min(i, Math.floor(rng.next() * (i + 1)));
      [order[i], order[j]] = [order[j]!, order[i]!];
    }
    for (let i = 0; i + 1 < n; i += 2) add(order[i]!, order[i + 1]!);
  }

  for (let i = 0; i < n; i++) {
    for (let a = 0; a < config.anchorGames; a++) {
      if (a % 2 === 0) add(i, 'bob');
      else add('bob', i);
    }
  }
  return specs;
}
