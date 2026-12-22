import { mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { DEFAULT_CONFIG, applyAction, newGame } from '@go-life/engine';
import { parseLibrary, serializeLibrary } from './format';
import { drawPly, generateLibrary, generateSlot, writeLibrary } from './generate';
import type { GeneratorConfig } from './generate';
import { parseArgs } from './cli';

const ENGINE = 'e'.repeat(64);

function cfg(over: Partial<GeneratorConfig> = {}): GeneratorConfig {
  return {
    librarySeed: 11,
    boardSize: 9,
    perSide: 3,
    plyRange: [4, 40],
    postActivationShare: 0.5,
    bobMixShare: 0,
    engineVersion: ENGINE,
    ...over,
  };
}

describe('drawPly', () => {
  it('keeps the parity and respects the activation split', () => {
    const a = DEFAULT_CONFIG.lifeActivationTurn;
    for (const parity of [0, 1]) {
      for (let i = 0; i < 20; i++) {
        const post = drawPly([20, 120], a, 1, parity, i / 20, 0.37);
        const pre = drawPly([20, 120], a, 0, parity, i / 20, 0.37);
        expect(post).toBeGreaterThan(a);
        expect(post % 2).toBe(parity);
        expect(pre).toBeLessThanOrEqual(120);
        expect(pre % 2).toBe(parity);
      }
    }
  });

  it('falls back to the other interval when one is empty', () => {
    // range entirely above the activation turn, share 0 asks for the empty pre interval
    expect(drawPly([30, 40], DEFAULT_CONFIG.lifeActivationTurn, 0, 0, 0.5, 0.5)).toBeGreaterThan(15);
  });
});

describe('Opening_Generator', () => {
  it('replays every stored position and gives equal bytes for 1 and 3 workers', async () => {
    const c = cfg();
    const one = serializeLibrary(await generateLibrary(c, { workers: 1 }));
    const three = serializeLibrary(await generateLibrary(c, { workers: 3 }));
    expect(three).toBe(one);
    const lib = parseLibrary(one);
    expect(lib.header.counts).toEqual({ black: 3, white: 3, total: 6 });
    expect(lib.header.gameConfig.lifeActivationTurn).toBe(DEFAULT_CONFIG.lifeActivationTurn);
    lib.positions.forEach((p, k) => {
      expect(p.toMove).toBe(k % 2 === 0 ? 'black' : 'white');
      let s = newGame(lib.header.gameConfig);
      for (const m of p.moves) {
        const r = applyAction(s, m < 0 ? { type: 'pass' } : { type: 'place', point: m });
        expect(r.ok).toBe(true);
        if (r.ok) s = r.state;
      }
      expect(s.status).toBe('playing');
      expect(s.toMove).toBe(p.toMove);
      expect(p.ply).toBe(p.moves.length);
      expect(p.ply).toBeGreaterThanOrEqual(4);
      expect(p.ply).toBeLessThanOrEqual(40);
    });
  });

  it('puts every ply above the activation turn when postActivationShare is 1', () => {
    for (let k = 0; k < 4; k++) {
      expect(generateSlot(cfg({ postActivationShare: 1 }), k).ply).toBeGreaterThan(DEFAULT_CONFIG.lifeActivationTurn);
    }
  });

  it('mixes in Bob games when bobMixShare is 1', () => {
    expect(generateSlot(cfg({ bobMixShare: 1 }), 0).agents).toBe('bob-proliferator');
  });

  it('writes atomically without leaving temporary files', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'openings-'));
    try {
      const out = join(dir, 'sub', 'lib.json');
      await writeLibrary(out, cfg({ perSide: 1 }), { workers: 1 });
      expect(parseLibrary(readFileSync(out, 'utf8')).positions).toHaveLength(2);
      expect(readdirSync(join(dir, 'sub'))).toEqual(['lib.json']);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('openings CLI arguments', () => {
  it('uses the documented defaults', () => {
    const o = parseArgs([], ENGINE);
    expect(o.config.perSide).toBe(2000);
    expect(o.config.plyRange).toEqual([20, 120]);
    expect(o.out.replace(/\\/g, '/').endsWith('runs/openings/library-19.json')).toBe(true);
  });

  it('rejects bad values with a message naming the option', () => {
    expect(() => parseArgs(['--per-side', 'x'], ENGINE)).toThrow(/--per-side/);
    expect(() => parseArgs(['--bogus', '1'], ENGINE)).toThrow(/--bogus/);
    expect(() => parseArgs(['--ply-min', '50', '--ply-max', '40'], ENGINE)).toThrow(/plyRange/);
  });
});
