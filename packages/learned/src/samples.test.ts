import { describe, expect, it } from 'vitest';
import fc from 'fast-check';
import { bytesPerBitPlane } from './encoding/enc-v1';
import { readSamples, sampleFields, writeSamples, type Sample } from './samples';

function sampleArb(size: number): fc.Arbitrary<Sample> {
  const nBits = 4 * bytesPerBitPlane(size);
  return fc.record({
    bits: fc.uint8Array({ minLength: nBits, maxLength: nBits }),
    scalars: fc
      .array(fc.float({ noNaN: true, noDefaultInfinity: true }), { minLength: 4, maxLength: 4 })
      .map((a) => Float32Array.from(a)),
    action: fc.integer({ min: 0, max: size * size }),
    reward: fc.constantFrom(-1, 0, 1),
    temperature: fc.float({ noNaN: true, noDefaultInfinity: true }).map((x) => Math.fround(x)),
    flags: fc.integer({ min: 0, max: 255 }),
  });
}

describe('sample file format', () => {
  it('record size for 19x19 is 4*46 + 16 + 2 + 1 + 4 + 1 bytes', () => {
    expect(sampleFields(19).recordSize).toBe(184 + 16 + 8);
  });

  it('round trips any list of samples', () => {
    for (const size of [9, 13, 19]) {
      fc.assert(
        fc.property(fc.array(sampleArb(size), { maxLength: 5 }), (samples) => {
          const bytes = writeSamples(size, samples);
          const back = readSamples(bytes);
          expect(back.header.boardSize).toBe(size);
          expect(back.samples).toEqual(samples);
          expect(writeSamples(size, back.samples)).toEqual(bytes);
        }),
        { numRuns: 30 },
      );
    }
  });

  it('rejects bad magic and truncated data', () => {
    const bytes = writeSamples(9, []);
    const bad = bytes.slice();
    bad[0] = 0;
    expect(() => readSamples(bad)).toThrow(/magic/);
    const s: Sample = {
      bits: new Uint8Array(4 * bytesPerBitPlane(9)),
      scalars: new Float32Array(4),
      action: 81,
      reward: 0,
      temperature: 1,
      flags: 1,
    };
    const full = writeSamples(9, [s]);
    expect(() => readSamples(full.subarray(0, full.length - 1))).toThrow(/length/);
  });
});
