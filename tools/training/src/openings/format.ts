/**
 * Opening library format (design section 9): canonical JSON with sorted keys,
 * strict parsing and validation.
 */
import { sha256Hex, utf8Encode } from '@go-life/learned';
import type { GameConfig } from '@go-life/engine';

export const OPENING_FORMAT = 'glopen-v1' as const;

export type OpeningAgents = 'proliferator-proliferator' | 'bob-proliferator';
export type OpeningSide = 'black' | 'white';

export interface OpeningPosition {
  toMove: OpeningSide;
  /** Equals `moves.length`. */
  ply: number;
  agents: OpeningAgents;
  gameSeed: number;
  /** Accepted actions: point index `y * size + x`, or -1 for a pass. */
  moves: number[];
}

export interface OpeningHeader {
  format: typeof OPENING_FORMAT;
  generatorVersion: number;
  engineVersion: string;
  agentVersion: string;
  librarySeed: number;
  boardSize: number;
  gameConfig: GameConfig;
  plyRange: [number, number];
  postActivationShare: number;
  bobMixShare: number;
  perSide: number;
  counts: { black: number; white: number; total: number };
  /** SHA-256 of the canonical JSON of `positions` (no trailing newline). */
  bodySha256: string;
}

export interface OpeningLibrary {
  header: OpeningHeader;
  positions: OpeningPosition[];
}

export class OpeningLibraryError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'OpeningLibraryError';
  }
}

function sortKeys(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(sortKeys);
  if (v && typeof v === 'object') {
    const o = v as Record<string, unknown>;
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(o).sort()) if (o[k] !== undefined) out[k] = sortKeys(o[k]);
    return out;
  }
  return v;
}

/** Compact JSON with sorted object keys, no trailing newline. */
export function canonicalBody(value: unknown): string {
  return JSON.stringify(sortKeys(value));
}

/** SHA-256 over the canonical JSON of the positions. */
export function computeBodySha256(positions: readonly OpeningPosition[]): string {
  return sha256Hex(utf8Encode(canonicalBody(positions)));
}

/** Counts of positions per side. */
export function countPositions(positions: readonly OpeningPosition[]): OpeningHeader['counts'] {
  let black = 0;
  let white = 0;
  for (const p of positions) {
    if (p.toMove === 'black') black++;
    else white++;
  }
  return { black, white, total: positions.length };
}

/** Canonical file text: sorted keys, compact, ending with a newline. */
export function serializeLibrary(lib: OpeningLibrary): string {
  return `${canonicalBody(lib)}\n`;
}

const isInt = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v);
const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);

/** Returns the list of problems found (empty when the library is valid). */
export function validateLibrary(lib: OpeningLibrary): string[] {
  const errs: string[] = [];
  const h = lib.header;
  if (h.format !== OPENING_FORMAT) errs.push(`header.format must be ${OPENING_FORMAT}`);
  if (h.plyRange[0] > h.plyRange[1]) errs.push('header.plyRange must be ascending');
  lib.positions.forEach((p, i) => {
    if (p.ply !== p.moves.length) errs.push(`positions[${i}].ply (${p.ply}) does not equal moves.length (${p.moves.length})`);
    const n = h.boardSize * h.boardSize;
    if (!p.moves.every((m) => isInt(m) && m >= -1 && m < n)) errs.push(`positions[${i}].moves holds an invalid action`);
  });
  const c = countPositions(lib.positions);
  if (h.counts.black !== c.black || h.counts.white !== c.white || h.counts.total !== c.total) {
    errs.push(`header.counts ${JSON.stringify(h.counts)} disagree with positions ${JSON.stringify(c)}`);
  }
  if (h.bodySha256 !== computeBodySha256(lib.positions)) errs.push('header.bodySha256 does not match the positions');
  return errs;
}

function parseHeader(h: unknown): OpeningHeader {
  if (!isObj(h)) throw new OpeningLibraryError('header must be an object');
  if (h.format !== OPENING_FORMAT) throw new OpeningLibraryError(`header.format must be ${OPENING_FORMAT}`);
  const ints = ['generatorVersion', 'librarySeed', 'boardSize', 'perSide'] as const;
  for (const k of ints) if (!isInt(h[k])) throw new OpeningLibraryError(`header.${k} must be an integer`);
  for (const k of ['engineVersion', 'agentVersion', 'bodySha256'] as const) {
    if (typeof h[k] !== 'string') throw new OpeningLibraryError(`header.${k} must be a string`);
  }
  if (!/^[0-9a-f]{64}$/.test(h.bodySha256 as string)) throw new OpeningLibraryError('header.bodySha256 must be 64 lowercase hex characters');
  for (const k of ['postActivationShare', 'bobMixShare'] as const) {
    const v = h[k];
    if (typeof v !== 'number' || !(v >= 0 && v <= 1)) throw new OpeningLibraryError(`header.${k} must be a number in [0, 1]`);
  }
  if (!isObj(h.gameConfig)) throw new OpeningLibraryError('header.gameConfig must be an object');
  const pr = h.plyRange;
  if (!Array.isArray(pr) || pr.length !== 2 || !isInt(pr[0]) || !isInt(pr[1])) {
    throw new OpeningLibraryError('header.plyRange must be two integers');
  }
  const c = h.counts;
  if (!isObj(c) || !isInt(c.black) || !isInt(c.white) || !isInt(c.total)) {
    throw new OpeningLibraryError('header.counts must hold integers black, white and total');
  }
  return h as unknown as OpeningHeader;
}

function parsePosition(p: unknown, i: number): OpeningPosition {
  const at = `positions[${i}]`;
  if (!isObj(p)) throw new OpeningLibraryError(`${at} must be an object`);
  if (p.toMove !== 'black' && p.toMove !== 'white') throw new OpeningLibraryError(`${at}.toMove must be black or white`);
  if (p.agents !== 'proliferator-proliferator' && p.agents !== 'bob-proliferator') {
    throw new OpeningLibraryError(`${at}.agents is not a known agent mix`);
  }
  if (!isInt(p.ply)) throw new OpeningLibraryError(`${at}.ply must be an integer`);
  if (!isInt(p.gameSeed)) throw new OpeningLibraryError(`${at}.gameSeed must be an integer`);
  if (!Array.isArray(p.moves) || !p.moves.every(isInt)) throw new OpeningLibraryError(`${at}.moves must be an array of integers`);
  if (p.ply !== p.moves.length) throw new OpeningLibraryError(`${at}.ply (${p.ply}) does not equal moves.length (${p.moves.length})`);
  return p as unknown as OpeningPosition;
}

/** Strict parse. Throws `OpeningLibraryError` naming the first problem. */
export function parseLibrary(text: string): OpeningLibrary {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch (e) {
    throw new OpeningLibraryError(`not valid JSON: ${(e as Error).message}`);
  }
  if (!isObj(raw)) throw new OpeningLibraryError('library must be an object');
  const header = parseHeader(raw.header);
  if (!Array.isArray(raw.positions)) throw new OpeningLibraryError('positions must be an array');
  const positions = raw.positions.map(parsePosition);
  const lib: OpeningLibrary = { header, positions };
  const errs = validateLibrary(lib);
  if (errs.length > 0) throw new OpeningLibraryError(errs[0]!);
  return lib;
}
