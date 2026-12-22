import { describe, expect, it } from 'vitest';
import { barFor, meetsMin, meetsTarget } from './bars';
import { learnedColor, matchStats, wilsonInterval } from './stats';

describe('arena stats', () => {
  it('50 games at 0.5 has half-width about 13 points', () => {
    const [lo, hi] = wilsonInterval(25, 50);
    expect((hi - lo) / 2).toBeGreaterThan(0.12);
    expect((hi - lo) / 2).toBeLessThan(0.14);
  });

  it('counts draws as half a win and handles zero games', () => {
    expect(matchStats({ wins: 1, losses: 1, draws: 2 }).winRate).toBe(0.5);
    expect(matchStats({ wins: 0, losses: 0, draws: 0 }).ci95).toEqual([0, 1]);
  });

  it('alternates colors', () => {
    expect([0, 1, 2, 3].map(learnedColor)).toEqual(['black', 'white', 'black', 'white']);
  });
});

describe('arena bars', () => {
  it('compares win rate to the bars inclusively', () => {
    const bar = barFor('rl-bot', 'uct-mcts')!;
    expect(bar).toEqual({ min: 0.25, target: 0.4 });
    expect(meetsMin(0.25, bar)).toBe(true);
    expect(meetsMin(0.24, bar)).toBe(false);
    expect(meetsTarget(0.4, bar)).toBe(true);
    expect(barFor('evo-bot', 'rl-bot')).toBeUndefined();
  });
});
