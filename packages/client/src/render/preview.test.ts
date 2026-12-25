import { describe, expect, it } from 'vitest';
import { applyAction, findGroup, legalMoves, newGame, type GameState } from '@go-life/engine';
import { createRng } from '../ai/search';
import { atariStones, previewTurn } from './preview';

function place(s: GameState, ...points: number[]): GameState {
  for (const point of points) {
    const r = applyAction(s, { type: 'place', point });
    if (!r.ok) throw new Error(`placement at ${point} rejected: ${r.reason}`);
    s = r.state;
  }
  return s;
}

/** Seeded random legal games, sampled every few plies. */
function sampledStates(size: 9 | 13, games: number, plies: number): GameState[] {
  const out: GameState[] = [];
  for (let g = 0; g < games; g++) {
    const rng = createRng(1000 + g);
    let s = newGame({ size });
    for (let i = 0; i < plies && s.status === 'playing'; i++) {
      const moves = legalMoves(s);
      const r = moves.length
        ? applyAction(s, { type: 'place', point: moves[Math.floor(rng() * moves.length)]! })
        : applyAction(s, { type: 'pass' });
      if (!r.ok) break;
      s = r.state;
      if (i % 3 === 0) out.push(s);
    }
  }
  return out;
}

describe('previewTurn', () => {
  it('marks a corner stone with one liberty as in atari', () => {
    // Black at 0 (corner of 9x9), White at 1: Black's only liberty is 9.
    const s = place(newGame({ size: 9, lifeActivationTurn: 50 }), 0, 1);
    expect(atariStones(s.board)).toContain(0);
    expect(previewTurn(s).atari).toContain(0);
  });

  it('marks exactly the stones whose group has one liberty', () => {
    for (const s of sampledStates(9, 6, 40)) {
      const expected: number[] = [];
      for (let p = 0; p < s.board.length; p++) {
        if (s.board[p] !== 0 && findGroup(s.board, p)!.liberties.length === 1) expected.push(p);
      }
      expect(previewTurn(s).atari).toEqual(expected);
    }
  });

  it('matches the Engine: post-Life captures equal those of a pass', () => {
    let compared = 0;
    for (const s of [...sampledStates(9, 8, 60), ...sampledStates(13, 3, 60)]) {
      const pass = applyAction(s, { type: 'pass' });
      if (!pass.ok) continue; // a pass can be refused by the repetition rule
      const engine = [...pass.trace.removedByGoAfterLife].sort((a, b) => a - b);
      expect(previewTurn(s).capturedAfterLife).toEqual(engine);
      compared++;
    }
    expect(compared).toBeGreaterThan(20);
  });

  it('shows a capture the Engine makes in the Go step after Life', () => {
    // Before the activation turn the Life step is skipped, so the Go step runs on the board as is.
    // A black corner stone with both liberties filled (not reachable by legal play, built directly)
    // is removed there, which exercises the marker and checks it against the Engine.
    const board = new Uint8Array(81);
    board[0] = 1;
    board[1] = 2;
    board[9] = 2;
    const s: GameState = { ...newGame({ size: 9 }), board, positionKeys: new Set<string>() };
    const pass = applyAction(s, { type: 'pass' });
    expect(pass.ok).toBe(true);
    if (!pass.ok) return;
    expect(pass.trace.removedByGoAfterLife).toEqual([0]);
    expect(previewTurn(s).capturedAfterLife).toEqual([0]);
  });
  it('does not change the state it previews', () => {
    const s = place(newGame({ size: 9 }), 40, 41, 31, 49);
    const before = s.board.slice();
    previewTurn(s);
    expect(Array.from(s.board)).toEqual(Array.from(before));
  });
});