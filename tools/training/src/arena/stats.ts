/**
 * Arena statistics (Requirements 15.3, 15.5): win rate, 95% Wilson interval
 * and the color alternation rule.
 */
import type { Team } from '@go-life/engine';

export interface MatchCounts {
  wins: number;
  losses: number;
  draws: number;
}

export interface MatchStats extends MatchCounts {
  games: number;
  winRate: number;
  ci95: [number, number];
}

/** Two-sided 95% normal quantile. */
export const Z95 = 1.959963984540054;

/** Wilson score interval for `successes` out of `n` trials; successes may be fractional. */
export function wilsonInterval(successes: number, n: number, z: number = Z95): [number, number] {
  if (n <= 0) return [0, 1];
  const p = successes / n;
  const z2 = z * z;
  const denom = 1 + z2 / n;
  const center = (p + z2 / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / denom;
  return [Math.max(0, center - half), Math.min(1, center + half)];
}

/** Draws count as half a win. Returns a zero rate with the full interval for no games. */
export function matchStats(counts: MatchCounts): MatchStats {
  const games = counts.wins + counts.losses + counts.draws;
  const successes = counts.wins + 0.5 * counts.draws;
  const winRate = games > 0 ? successes / games : 0;
  return { ...counts, games, winRate, ci95: wilsonInterval(successes, games) };
}

/** The learned player is Black in even-numbered games and White in odd-numbered games. */
export function learnedColor(gameIndex: number): Team {
  return gameIndex % 2 === 0 ? 'black' : 'white';
}
