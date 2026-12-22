/**
 * Seeded pseudo-random number generator (mulberry32). Produces the same
 * sequence as `createRng` in the client's `ai/search.ts` for any seed.
 */
export class Mulberry32 {
  private state: number;

  constructor(seed: number) {
    this.state = seed >>> 0;
  }

  /** Next value in [0, 1). */
  next(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Current internal state as an unsigned 32-bit integer. */
  getState(): number {
    return this.state;
  }

  /** Restore the internal state; the value is reduced to uint32. */
  setState(state: number): void {
    this.state = state >>> 0;
  }
}

/** murmur3 32-bit finalizer (avalanche). */
function fmix32(h: number): number {
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return h >>> 0;
}

/**
 * Derive an unsigned 32-bit seed from integers. Pure and order sensitive:
 * each input is folded into the running value, then avalanched.
 */
export function deriveSeed(...ints: number[]): number {
  let h = 0x9e3779b9;
  for (const v of ints) {
    h = fmix32((h ^ (v >>> 0)) + 0x7f4a7c15);
    h = fmix32(Math.imul(h, 0x2545f491) ^ (h >>> 15));
  }
  return fmix32(h ^ ints.length) >>> 0;
}
