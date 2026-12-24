import { describe, expect, it } from 'vitest';
import { applyAction, newGame } from '@go-life/engine';
import type { GameState } from '@go-life/engine';
import type { AfterstateValueManifest } from '../artifact/manifest';
import { makeFixtureAfterstateNetwork } from '../fixtures';
import { buildAfterstateValueModel, type AfterstateValueModel } from '../net/afterstateNet';
import { terminalScore } from '../heuristic/evaluator';
import { Mulberry32 } from '../rng';
import { chooseLookaheadMove } from './lookaheadMove';

function manifestFor(net: ReturnType<typeof makeFixtureAfterstateNetwork>, passMinTurn = 60): AfterstateValueManifest {
  return {
    formatVersion: 1,
    kind: 'afterstate-value',
    player: 'rl-bot',
    supportedSizes: [9, 19],
    weightsFile: 'w',
    weightBytes: 0,
    sha256: '',
    sizeCapBytes: 1,
    seed: 1,
    trainedAt: '2024-01-01T00:00:00.000Z',
    progress: { unit: 'iteration', count: 1, trainingSeconds: 1 },
    experimental: true,
    encodingVersion: 'enc-v1',
    layers: net.layers,
    search: { radius: 2, maxCandidates: 32 },
    policy: { passMinTurn },
    valuePerspective: 'to-move-negated',
  };
}

function playout(size: 9 | 13 | 19, plies: number): GameState {
  let s = newGame({ size, lifeActivationTurn: 50 });
  const rng = new Mulberry32(7);
  for (let i = 0; i < plies; i++) {
    const p = Math.floor(rng.next() * size * size);
    const r = applyAction(s, { type: 'place', point: p });
    if (r.ok) s = r.state;
  }
  return s;
}

const g = globalThis as unknown as { performance: { now(): number }; console: { log(s: string): void } };

describe('chooseLookaheadMove', () => {
  const net = makeFixtureAfterstateNetwork({ blocks: 2, channels: 16, seed: 5 });
  const manifest = manifestFor(net);
  const model = buildAfterstateValueModel(manifest, net.weights);

  it('returns an action the Engine accepts, deterministically, without modifying the state', () => {
    const s = playout(9, 14);
    const board = Uint8Array.from(s.board);
    const a = chooseLookaheadMove(s, model, manifest, new Mulberry32(3));
    const b = chooseLookaheadMove(s, model, manifest, new Mulberry32(3));
    expect(a).toEqual(b);
    expect(Array.from(s.board)).toEqual(Array.from(board));
    if (a.kind !== 'action') throw new Error('expected action');
    expect(applyAction(s, a.action).ok).toBe(true);
  });

  it('plays the point nearest the center on an empty board', () => {
    const r = chooseLookaheadMove(newGame({ size: 9 }), model, manifest, new Mulberry32(1));
    expect(r).toEqual({ kind: 'action', action: { type: 'place', point: 40 } });
  });

  it('evaluates all afterstates in one batched call', () => {
    const s = playout(9, 14);
    const values: number[] = [];
    const spy: AfterstateValueModel = {
      ...model,
      forwardBatch(inputs, size) {
        const out = model.forwardBatch(inputs, size);
        values.push(...out);
        return out;
      },
    };
    const r = chooseLookaheadMove(s, spy, manifest, new Mulberry32(1));
    expect(values.length).toBeGreaterThan(1);
    expect(r.kind).toBe('action');
  });

  it('falls back when every value is non-finite', () => {
    const s = playout(9, 14);
    const nan: AfterstateValueModel = { ...model, forwardBatch: (inputs) => new Float64Array(inputs.length).fill(NaN) };
    expect(chooseLookaheadMove(s, nan, manifest, new Mulberry32(1))).toEqual({ kind: 'fallback', reason: 'non-finite' });
  });

  it('still plays when only some values are non-finite', () => {
    const s = playout(9, 14);
    let n = 0;
    const m: AfterstateValueModel = {
      ...model,
      forwardBatch: (inputs) => {
        const out = new Float64Array(inputs.length).fill(0.5);
        out[0] = NaN;
        out[1] = -0.9; // best for the mover after negation
        n = inputs.length;
        return out;
      },
    };
    const r = chooseLookaheadMove(s, m, manifest, new Mulberry32(1));
    expect(n).toBeGreaterThan(2);
    expect(r.kind).toBe('action');
  });

  /** Model that records the size of each batch and returns a constant value. */
  function counting(value: number): { model: AfterstateValueModel; sizes: number[] } {
    const sizes: number[] = [];
    return {
      sizes,
      model: {
        ...model,
        forwardBatch: (inputs) => {
          sizes.push(inputs.length);
          return new Float64Array(inputs.length).fill(value);
        },
      },
    };
  }

  it('adds the pass afterstate exactly from passMinTurn on', () => {
    const s = playout(9, 14);
    const before = counting(0);
    const after = counting(0);
    chooseLookaheadMove(s, before.model, manifestFor(net, s.turnNumber + 1), new Mulberry32(1));
    chooseLookaheadMove(s, after.model, manifestFor(net, s.turnNumber), new Mulberry32(1));
    expect(before.sizes).toHaveLength(1);
    expect(after.sizes).toEqual([before.sizes[0]! + 1]);
  });

  it('never passes below passMinTurn when placements are available', () => {
    const s = playout(9, 14);
    const r = chooseLookaheadMove(s, counting(0).model, manifestFor(net, s.turnNumber + 1), new Mulberry32(1));
    expect(r.kind === 'action' && r.action.type).toBe('place');
  });

  it('scores a game-ending candidate by the terminal score without asking the network', () => {
    const s0 = playout(9, 14);
    const first = applyAction(s0, { type: 'pass' });
    if (!first.ok) throw new Error('pass rejected');
    const s = first.state; // a second pass ends the game
    const end = applyAction(s, { type: 'pass' });
    if (!end.ok || end.state.status !== 'ended') throw new Error('expected the second pass to end the game');
    const terminal = terminalScore(end.state, s.toMove);
    const open = counting(1); // every non-terminal candidate scores -1
    const plain = counting(1);
    const r = chooseLookaheadMove(s, open.model, manifestFor(net, 0), new Mulberry32(1));
    chooseLookaheadMove(s, plain.model, manifestFor(net, s.turnNumber + 1), new Mulberry32(1));
    expect(open.sizes).toEqual(plain.sizes); // the terminal pass is not sent to the network
    if (terminal !== null && terminal > 0) expect(r).toEqual({ kind: 'action', action: { type: 'pass' } });
    if (terminal !== null && terminal < 0) expect(r.kind === 'action' && r.action.type).toBe('place');
  });

  it('passes without calling the network when no candidate is legal', () => {
    const full = { ...newGame({ size: 9 }), board: new Uint8Array(81).fill(1) };
    const spy = counting(0);
    const r = chooseLookaheadMove(full, spy.model, manifestFor(net, 0), new Mulberry32(1));
    expect(r).toEqual({ kind: 'action', action: { type: 'pass' } });
    expect(spy.sizes).toEqual([]);
  });

  it('passes when the state is finished', () => {
    const s = { ...newGame({ size: 9 }), status: 'ended' as const };
    expect(chooseLookaheadMove(s, model, manifest, new Mulberry32(1))).toEqual({ kind: 'action', action: { type: 'pass' } });
  });

  it('returns an action on a 19x19 position', () => {
    const s = playout(19, 30);
    const r = chooseLookaheadMove(s, model, manifest, new Mulberry32(2));
    expect(r.kind).toBe('action');
  });

  it('reports per-move timing on 19x19 with 32 candidates', () => {
    const s = playout(19, 44);
    expect(s.status).toBe('playing');
    chooseLookaheadMove(s, model, manifest, new Mulberry32(1)); // warm-up
    const times: number[] = [];
    for (let i = 0; i < 10; i++) {
      const t0 = g.performance.now();
      chooseLookaheadMove(s, model, manifest, new Mulberry32(i));
      times.push(g.performance.now() - t0);
    }
    times.sort((a, b) => a - b);
    g.console.log(`turn ${s.turnNumber} stones ${s.board.reduce((a, b) => a + (b ? 1 : 0), 0)}`);
    g.console.log(`lookahead 19x19 K=32 2x16: median ${times[5]!.toFixed(1)} ms, max ${times[9]!.toFixed(1)} ms`);
    expect(times[5]!).toBeLessThan(5000);
  });
});
