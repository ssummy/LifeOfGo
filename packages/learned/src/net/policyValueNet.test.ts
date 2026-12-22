import { describe, expect, it } from 'vitest';
import { applyAction, newGame } from '@go-life/engine';
import { makeFixtureNetwork, makeFixtureWeights } from '../fixtures';
import { buildPolicyValueModel } from './policyValueNet';
import { encodePacked, expandPacked } from '../encoding/enc-v1';
import { Mulberry32 } from '../rng';
import { chooseRlMove, sampleRlMove } from '../players/rlMove';
import { chooseEvoMove, evoCandidates } from '../players/evoMove';
import type { HeuristicManifest, PolicyValueManifest } from '../artifact/manifest';

function rlManifest(layers: PolicyValueManifest['layers'], passMinTurn = 60): PolicyValueManifest {
  return {
    formatVersion: 1,
    kind: 'policy-value',
    player: 'rl-bot',
    supportedSizes: [9, 13, 19],
    weightsFile: 'weights.bin',
    weightBytes: 0,
    sha256: '0'.repeat(64),
    sizeCapBytes: 1024 * 1024,
    seed: 1,
    trainedAt: '2024-01-01T00:00:00.000Z',
    progress: { unit: 'iteration', count: 0, trainingSeconds: 0 },
    experimental: true,
    encodingVersion: 'enc-v1',
    layers,
    policy: { passMinTurn },
  };
}

function evoManifest(L: number): HeuristicManifest {
  return {
    formatVersion: 1,
    kind: 'heuristic-weights',
    player: 'evo-bot',
    supportedSizes: [9, 13, 19],
    weightsFile: 'weights.bin',
    weightBytes: L * 4,
    sha256: '0'.repeat(64),
    sizeCapBytes: 16 * 1024,
    seed: 1,
    trainedAt: '2024-01-01T00:00:00.000Z',
    progress: { unit: 'generation', count: 0, trainingSeconds: 0 },
    experimental: true,
    featureSetVersion: `feat-v1/${L}`,
    weightCount: L,
    search: { radius: 2, maxCandidates: 80 },
  };
}

describe('policy/value network smoke test', () => {
  for (const size of [9, 13, 19] as const) {
    it(`produces finite outputs on ${size}x${size}`, () => {
      const net = makeFixtureNetwork({ blocks: 2, channels: 8, seed: 7 });
      const model = buildPolicyValueModel(rlManifest(net.layers), net.weights);
      let state = newGame({ size });
      for (const p of [size + 1, 2 * size + 3, 3 * size + 2]) {
        const r = applyAction(state, { type: 'place', point: p });
        if (r.ok) state = r.state;
      }
      const input = expandPacked(encodePacked(state));
      const out = model.forward(input, size, { value: true });
      expect(out.logits.length).toBe(size * size);
      expect(out.logits.every(Number.isFinite)).toBe(true);
      expect(Number.isFinite(out.pass)).toBe(true);
      expect(Number.isFinite(out.value)).toBe(true);
      expect(Math.abs(out.value!)).toBeLessThanOrEqual(1);
      expect(new Set(out.logits).size).toBeGreaterThan(1);
    });
  }
});

describe('move functions', () => {
  it('RL choose and sample return legal actions on every size', () => {
    const net = makeFixtureNetwork({ blocks: 1, channels: 4, seed: 3 });
    const model = buildPolicyValueModel(rlManifest(net.layers), net.weights);
    for (const size of [9, 13, 19] as const) {
      const state = newGame({ size });
      const manifest = rlManifest(net.layers);
      const a = chooseRlMove(state, model, manifest, new Mulberry32(1));
      const b = sampleRlMove(state, model, manifest, new Mulberry32(1), 1);
      for (const r of [a, b]) {
        expect(r.kind).toBe('action');
        if (r.kind === 'action') expect(applyAction(state, r.action).ok).toBe(true);
      }
      // Pass is not allowed before passMinTurn.
      expect(a.kind === 'action' && a.action.type).toBe('place');
    }
  });

  it('RL choose is deterministic', () => {
    const net = makeFixtureNetwork({ blocks: 1, channels: 4, seed: 3 });
    const model = buildPolicyValueModel(rlManifest(net.layers), net.weights);
    const state = newGame({ size: 9 });
    const m = rlManifest(net.layers);
    expect(chooseRlMove(state, model, m, new Mulberry32(5))).toEqual(chooseRlMove(state, model, m, new Mulberry32(5)));
  });

  it('Evo candidates: empty board gives the center, cap is respected', () => {
    expect(evoCandidates(new Uint8Array(81), 2, 80)).toEqual([40]);
    const board = new Uint8Array(81);
    board[40] = 1;
    const c = evoCandidates(board, 2, 5);
    expect(c.length).toBe(5);
    expect(c).not.toContain(40);
  });

  it('Evo move is legal on every size', () => {
    const weights = makeFixtureWeights({ L: 32, seed: 2 });
    for (const size of [9, 13, 19] as const) {
      let state = newGame({ size });
      const r1 = applyAction(state, { type: 'place', point: Math.floor((size * size) / 2) });
      if (r1.ok) state = r1.state;
      const r = chooseEvoMove(state, weights, evoManifest(32), new Mulberry32(1));
      expect(r.kind).toBe('action');
      if (r.kind === 'action') expect(applyAction(state, r.action).ok).toBe(true);
    }
  });
});
