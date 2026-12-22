import { describe, expect, it } from 'vitest';
import * as fc from 'fast-check';
import { DEFAULT_CONFIG } from '@go-life/engine';
import { OPENING_TAG } from '@go-life/learned';
import { chooseOpening } from './choose';
import {
  OpeningLibraryError,
  computeBodySha256,
  countPositions,
  parseLibrary,
  serializeLibrary,
  validateLibrary,
} from './format';
import type { OpeningLibrary, OpeningPosition } from './format';

function makeLibrary(): OpeningLibrary {
  const positions: OpeningPosition[] = [
    { toMove: 'white', ply: 3, agents: 'proliferator-proliferator', gameSeed: 7, moves: [0, 1, -1] },
    { toMove: 'black', ply: 2, agents: 'bob-proliferator', gameSeed: 9, moves: [180, 181] },
  ];
  return {
    header: {
      format: 'glopen-v1',
      generatorVersion: 1,
      engineVersion: 'e'.repeat(64),
      agentVersion: 'a'.repeat(64),
      librarySeed: 5,
      boardSize: 19,
      gameConfig: { ...DEFAULT_CONFIG, size: 19 },
      plyRange: [2, 3],
      postActivationShare: 0.5,
      bobMixShare: 0,
      perSide: 1,
      counts: countPositions(positions),
      bodySha256: computeBodySha256(positions),
    },
    positions,
  };
}

describe('opening library format', () => {
  it('round-trips and serializes with sorted keys', () => {
    const lib = makeLibrary();
    const text = serializeLibrary(lib);
    expect(text.endsWith('\n')).toBe(true);
    expect(text.indexOf('"bodySha256"')).toBeLessThan(text.indexOf('"counts"'));
    expect(parseLibrary(text)).toEqual(lib);
    expect(serializeLibrary(parseLibrary(text))).toBe(text);
    expect(validateLibrary(lib)).toEqual([]);
  });

  it('rejects an unknown format, ply mismatch, wrong counts, a bad hash and wrong types', () => {
    const bad = (mut: (l: OpeningLibrary) => void): void => {
      const l = structuredClone(makeLibrary());
      mut(l);
      expect(() => parseLibrary(JSON.stringify(l))).toThrow(OpeningLibraryError);
    };
    bad((l) => ((l.header as { format: string }).format = 'glopen-v2'));
    bad((l) => (l.positions[0]!.ply = 4));
    bad((l) => (l.header.counts.total = 3));
    bad((l) => (l.header.bodySha256 = '0'.repeat(64)));
    bad((l) => (l.positions[1]!.moves = [180, 999]));
    bad((l) => ((l.positions[0] as unknown as { gameSeed: string }).gameSeed = 'x'));
    expect(() => parseLibrary('{nope')).toThrow(OpeningLibraryError);
  });
});

describe('chooseOpening', () => {
  it('is deterministic and uses the opening tag stream', () => {
    expect(OPENING_TAG).toBe(0x4f50454e);
    expect(chooseOpening(1, 2, 3, 1, 10)).toBe(chooseOpening(1, 2, 3, 1, 10));
  });

  it('share 0 is always the empty board and share 1 always picks an index', () => {
    fc.assert(
      fc.property(fc.nat(2 ** 31), fc.nat(1000), fc.nat(100000), fc.integer({ min: 1, max: 4000 }), (s, i, g, n) => {
        expect(chooseOpening(s, i, g, 0, n)).toBeNull();
        const idx = chooseOpening(s, i, g, 1, n);
        expect(idx).not.toBeNull();
        expect(idx!).toBeGreaterThanOrEqual(0);
        expect(idx!).toBeLessThan(n);
      }),
      { numRuns: 100 },
    );
  });
});
