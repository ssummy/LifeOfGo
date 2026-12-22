/** Win-rate bars on 19x19 (requirements, open question 9). */
export type LearnedId = 'rl-bot' | 'evo-bot';
export type BarOpponent = 'uct-mcts' | 'do-better-bob' | 'proliferator';

export interface Bar {
  min: number;
  target: number;
}

export const BARS: Record<LearnedId, Record<BarOpponent, Bar>> = {
  'rl-bot': {
    'do-better-bob': { min: 0.5, target: 0.55 },
    proliferator: { min: 0.5, target: 0.55 },
    'uct-mcts': { min: 0.25, target: 0.4 },
  },
  'evo-bot': {
    'do-better-bob': { min: 0.4, target: 0.5 },
    proliferator: { min: 0.4, target: 0.5 },
    'uct-mcts': { min: 0.1, target: 0.25 },
  },
};

/** The bar for a matchup, or undefined when the opponent has none (for example the other learned player). */
export function barFor(player: LearnedId, opponent: string): Bar | undefined {
  const row = BARS[player] as Record<string, Bar>;
  return Object.prototype.hasOwnProperty.call(row, opponent) ? row[opponent] : undefined;
}

export function meetsMin(winRate: number, bar: Bar): boolean {
  return winRate >= bar.min;
}

export function meetsTarget(winRate: number, bar: Bar): boolean {
  return winRate >= bar.target;
}
