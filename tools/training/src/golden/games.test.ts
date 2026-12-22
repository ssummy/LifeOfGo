import { DEFAULT_CONFIG, applyAction, newGame } from '@go-life/engine';
import type { Action } from '@go-life/engine';
import { describe, expect, it } from 'vitest';
import { handleDiffLine } from './diff-server';
import type { DiffResponse } from './diff-server';
import { GAME_POLICIES, MAX_TURNS, MIN_PLIES, boardString, playAcceptedGame, playGoldenGame } from './games';

describe('golden games', () => {
  const games = GAME_POLICIES.map((policy, i) =>
    playAcceptedGame({ size: 9, policy, seed: 1000 + i, name: `t-${policy}` }),
  );

  it('is deterministic for a seed', () => {
    const a = playGoldenGame({ size: 9, policy: 'bob-mixed', seed: 7, name: 'x' });
    const b = playGoldenGame({ size: 9, policy: 'bob-mixed', seed: 7, name: 'x' });
    expect(JSON.stringify(a)).toBe(JSON.stringify(b));
  });

  it('uses the Engine defaults and replays to the recorded boards', () => {
    for (const g of games) {
      expect(g.config.komi).toBe(DEFAULT_CONFIG.komi);
      expect(g.config.lifeActivationTurn).toBe(DEFAULT_CONFIG.lifeActivationTurn);
      let state = newGame(g.config);
      g.actions.forEach((action, i) => {
        const r = applyAction(state, action);
        if (!r.ok) throw new Error(`${g.name}: ply ${i} rejected`);
        state = r.state;
        expect(boardString(state.board)).toBe(g.plies[i]!.board);
      });
      expect(g.plies.length).toBeGreaterThanOrEqual(MIN_PLIES);
      expect(g.plies.length).toBeLessThanOrEqual(150);
      expect(g.result).toBeDefined();
      for (const p of g.plies) for (const rj of p.rejected) expect(rj.reason).not.toBe('game-over');
    }
  });

  it('stops truncated games at maxTurns without a result', () => {
    const g = playAcceptedGame({ size: 9, policy: 'random-legal', seed: 3, name: 'm', maxTurns: MAX_TURNS });
    expect(g.result).toBeUndefined();
    expect(g.plies.at(-1)!.turnNumber).toBe(MAX_TURNS);
    expect(g.plies.at(-1)!.status).toBe('playing');
    expect(g.finalScore.black.total).toBeGreaterThanOrEqual(0);
  });
});

describe('diff server', () => {
  it('prints the state after every prefix and reports rejections', () => {
    const actions: Action[] = [{ type: 'place', point: 0 }, { type: 'place', point: 0 }, { type: 'pass' }];
    const res = JSON.parse(handleDiffLine(JSON.stringify({ size: 9, actions }))) as DiffResponse;
    if (!res.ok) throw new Error(res.error);
    expect(res.steps).toHaveLength(4);
    expect(res.steps[1]!.accepted).toBe(true);
    expect(res.steps[2]).toMatchObject({ accepted: false, reason: 'occupied' });
    expect(res.steps[3]!.toMove).toBe('black');
    expect(res.steps[0]!.legalMoves).toHaveLength(81);
  });

  it('answers malformed input with an error line', () => {
    expect(JSON.parse(handleDiffLine('nope'))).toMatchObject({ ok: false });
    expect(JSON.parse(handleDiffLine('{"actions":[{"type":"bad"}]}'))).toMatchObject({ ok: false });
  });
});
