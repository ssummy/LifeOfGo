import { describe, expect, it } from 'vitest';
import { applyAction, newGame } from '@go-life/engine';
import { createRng, searchBestAction } from './search';

describe('searchBestAction (MCTS)', () => {
  it('returns an action the engine accepts, from an empty and a mid-game board', () => {
    let s = newGame({ size: 9 });
    for (let i = 0; i < 8; i++) {
      const a = searchBestAction(s, { budgetMs: 30, rng: createRng(i + 1) });
      const r = applyAction(s, a);
      expect(r.ok).toBe(true);
      if (r.ok) s = r.state;
    }
  });
});
