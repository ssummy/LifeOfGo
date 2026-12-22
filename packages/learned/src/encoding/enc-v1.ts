import { lifeGeneration } from '@go-life/engine';
import type { GameState } from '@go-life/engine';

/** Version string stored in RL manifests. */
export const ENC_V1_VERSION = 'enc-v1';
/** Number of planes of the expanded tensor. */
export const PLANES = 9;
export const ENC_V1_PLANES = PLANES;
/** Number of bit planes and scalars in a packed position. */
export const PACKED_BIT_PLANES = 4;
export const PACKED_SCALARS = 4;

export interface PackedPosition {
  size: number;
  /** 4 bit planes (expanded planes 0, 1, 7, 8), each `bytesPerBitPlane(size)` bytes, LSB first. */
  bits: Uint8Array;
  /** Expanded planes 3, 4, 5, 6. */
  scalars: Float32Array;
}

/**
 * How each expanded plane is produced from a packed position.
 * `index` is the bit plane index (kind 'bits'), the scalar index (kind 'scalar'), or 0 ('ones').
 */
export const PACKED_LAYOUT: ReadonlyArray<{ plane: number; kind: 'bits' | 'scalar' | 'ones'; index: number }> = [
  { plane: 0, kind: 'bits', index: 0 },
  { plane: 1, kind: 'bits', index: 1 },
  { plane: 2, kind: 'ones', index: 0 },
  { plane: 3, kind: 'scalar', index: 0 },
  { plane: 4, kind: 'scalar', index: 1 },
  { plane: 5, kind: 'scalar', index: 2 },
  { plane: 6, kind: 'scalar', index: 3 },
  { plane: 7, kind: 'bits', index: 2 },
  { plane: 8, kind: 'bits', index: 3 },
];

/** Bytes of one packed bit plane: ceil(size*size / 8). 46 for 19x19. */
export function bytesPerBitPlane(size: number): number {
  return Math.ceil((size * size) / 8);
}

function setBit(bits: Uint8Array, offset: number, i: number): void {
  bits[offset + (i >> 3)]! |= 1 << (i & 7);
}

function getBit(bits: Uint8Array, offset: number, i: number): number {
  return (bits[offset + (i >> 3)]! >> (i & 7)) & 1;
}

/** Encode a game state, relative to the side to move. */
export function encodePacked(state: GameState): PackedPosition {
  const size = state.config.size;
  const n = size * size;
  const bpp = bytesPerBitPlane(size);
  const bits = new Uint8Array(PACKED_BIT_PLANES * bpp);
  const ownCell = state.toMove === 'black' ? 1 : 2;
  const enemyCell = ownCell === 1 ? 2 : 1;
  const board = state.board;
  const next = lifeGeneration(board);
  for (let p = 0; p < n; p++) {
    const c = board[p];
    if (c === ownCell) setBit(bits, 0, p);
    else if (c === enemyCell) setBit(bits, bpp, p);
    const d = next[p];
    if (d === ownCell) setBit(bits, 2 * bpp, p);
    else if (d === enemyCell) setBit(bits, 3 * bpp, p);
  }
  const L = state.config.lifeActivationTurn;
  const t = state.turnNumber;
  const scalars = new Float32Array(PACKED_SCALARS);
  scalars[0] = state.toMove === 'black' ? 1 : 0;
  scalars[1] = t >= L ? 1 : 0;
  scalars[2] = Math.max(-1, Math.min(1, (t - L) / 100));
  scalars[3] = state.consecutivePasses / 2;
  return { size, bits, scalars };
}

/** Expand a packed position into a PLANES*N tensor, layout [plane][y][x]. */
export function expandPacked(p: PackedPosition): Float32Array {
  const n = p.size * p.size;
  const bpp = bytesPerBitPlane(p.size);
  const out = new Float32Array(PLANES * n);
  for (const entry of PACKED_LAYOUT) {
    const base = entry.plane * n;
    if (entry.kind === 'bits') {
      const off = entry.index * bpp;
      for (let i = 0; i < n; i++) out[base + i] = getBit(p.bits, off, i);
    } else if (entry.kind === 'ones') {
      out.fill(1, base, base + n);
    } else {
      out.fill(p.scalars[entry.index]!, base, base + n);
    }
  }
  return out;
}
