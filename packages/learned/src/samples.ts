import {
  ENC_V1_VERSION,
  PACKED_BIT_PLANES,
  PACKED_LAYOUT,
  PACKED_SCALARS,
  bytesPerBitPlane,
} from './encoding/enc-v1';

/** Version of the sample file format. */
export const SAMPLE_FORMAT_VERSION = 1;

/** File magic: `GLSAMP1` followed by a NUL byte. */
export const SAMPLE_MAGIC = new Uint8Array([0x47, 0x4c, 0x53, 0x41, 0x4d, 0x50, 0x31, 0x00]);

/** Bit 0 of `flags`: pass was allowed for this move. */
export const SAMPLE_FLAG_PASS_ALLOWED = 1;

/** One self-play training sample. */
export interface Sample {
  /** 4 packed bit planes (expanded planes 0, 1, 7, 8), `4 * bytesPerBitPlane(size)` bytes. */
  bits: Uint8Array;
  /** Expanded planes 3, 4, 5, 6. */
  scalars: Float32Array;
  /** Point index 0..size*size-1, or size*size for pass. */
  action: number;
  /** +1, -1 or 0 for the side to move. */
  reward: number;
  /** Sampling temperature used for this move. */
  temperature: number;
  /** Bit 0: pass was allowed for this move. */
  flags: number;
}

export type SampleFieldType = 'uint8' | 'float32' | 'int16' | 'int8';

export interface SampleField {
  name: string;
  type: SampleFieldType;
  /** Number of elements. */
  count: number;
  /** Byte offset inside a record. */
  offset: number;
}

export interface SampleHeader {
  formatVersion: number;
  encodingVersion: string;
  boardSize: number;
  packedLayout: Array<{ plane: number; kind: string; index: number }>;
  bytesPerBitPlane: number;
  recordSize: number;
  recordCount: number;
  fields: SampleField[];
}

const TYPE_SIZE: Record<SampleFieldType, number> = { uint8: 1, int8: 1, int16: 2, float32: 4 };

/** The record field list with byte offsets for a board size. */
export function sampleFields(boardSize: number): { fields: SampleField[]; recordSize: number } {
  const bpp = bytesPerBitPlane(boardSize);
  const spec: Array<[string, SampleFieldType, number]> = [
    ['bits', 'uint8', PACKED_BIT_PLANES * bpp],
    ['scalars', 'float32', PACKED_SCALARS],
    ['action', 'int16', 1],
    ['reward', 'int8', 1],
    ['temperature', 'float32', 1],
    ['flags', 'uint8', 1],
  ];
  const fields: SampleField[] = [];
  let offset = 0;
  for (const [name, type, count] of spec) {
    fields.push({ name, type, count, offset });
    offset += TYPE_SIZE[type] * count;
  }
  return { fields, recordSize: offset };
}

// The header is pure ASCII (JSON of numbers and identifiers), so no TextEncoder is needed.
function asciiEncode(s: string): Uint8Array {
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i) & 0x7f;
  return out;
}

function asciiDecode(b: Uint8Array): string {
  let s = '';
  for (let i = 0; i < b.length; i++) s += String.fromCharCode(b[i]!);
  return s;
}

function fail(msg: string): never {
  throw new Error(`invalid sample file: ${msg}`);
}

/** Serialize samples of one board size into a sample file. */
export function writeSamples(boardSize: number, samples: readonly Sample[]): Uint8Array {
  const bpp = bytesPerBitPlane(boardSize);
  const { fields, recordSize } = sampleFields(boardSize);
  const header: SampleHeader = {
    formatVersion: SAMPLE_FORMAT_VERSION,
    encodingVersion: ENC_V1_VERSION,
    boardSize,
    packedLayout: PACKED_LAYOUT.map((e) => ({ plane: e.plane, kind: e.kind, index: e.index })),
    bytesPerBitPlane: bpp,
    recordSize,
    recordCount: samples.length,
    fields,
  };
  const headerBytes = asciiEncode(JSON.stringify(header));
  const start = SAMPLE_MAGIC.length + 4 + headerBytes.length;
  const out = new Uint8Array(start + recordSize * samples.length);
  const view = new DataView(out.buffer);
  out.set(SAMPLE_MAGIC, 0);
  view.setUint32(SAMPLE_MAGIC.length, headerBytes.length, true);
  out.set(headerBytes, SAMPLE_MAGIC.length + 4);

  const [fBits, fScalars, fAction, fReward, fTemp, fFlags] = fields as [
    SampleField, SampleField, SampleField, SampleField, SampleField, SampleField,
  ];
  samples.forEach((s, i) => {
    if (s.bits.length !== fBits.count) throw new Error(`sample ${i}: bits length ${s.bits.length}, expected ${fBits.count}`);
    if (s.scalars.length !== PACKED_SCALARS) throw new Error(`sample ${i}: scalars length ${s.scalars.length}`);
    const base = start + i * recordSize;
    out.set(s.bits, base + fBits.offset);
    for (let k = 0; k < PACKED_SCALARS; k++) view.setFloat32(base + fScalars.offset + 4 * k, s.scalars[k]!, true);
    view.setInt16(base + fAction.offset, s.action, true);
    view.setInt8(base + fReward.offset, s.reward);
    view.setFloat32(base + fTemp.offset, s.temperature, true);
    view.setUint8(base + fFlags.offset, s.flags);
  });
  return out;
}

/** Parse a sample file. Throws on a malformed file. */
export function readSamples(bytes: Uint8Array): { header: SampleHeader; samples: Sample[] } {
  const m = SAMPLE_MAGIC.length;
  if (bytes.length < m + 4) fail('file too short');
  for (let i = 0; i < m; i++) if (bytes[i] !== SAMPLE_MAGIC[i]) fail('bad magic');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLen = view.getUint32(m, true);
  if (m + 4 + headerLen > bytes.length) fail('header exceeds file');
  let header: SampleHeader;
  try {
    header = JSON.parse(asciiDecode(bytes.subarray(m + 4, m + 4 + headerLen))) as SampleHeader;
  } catch {
    return fail('header is not valid JSON');
  }
  if (header.formatVersion !== SAMPLE_FORMAT_VERSION) fail(`unsupported formatVersion ${String(header.formatVersion)}`);
  if (header.encodingVersion !== ENC_V1_VERSION) fail(`unsupported encodingVersion ${String(header.encodingVersion)}`);
  if (!Number.isInteger(header.boardSize) || header.boardSize < 2) fail('bad boardSize');
  const expected = sampleFields(header.boardSize);
  if (header.recordSize !== expected.recordSize || header.bytesPerBitPlane !== bytesPerBitPlane(header.boardSize)) {
    fail('record layout does not match the board size');
  }
  const start = m + 4 + headerLen;
  const count = header.recordCount;
  if (!Number.isInteger(count) || count < 0 || bytes.length !== start + count * header.recordSize) {
    fail('record data length does not match recordCount');
  }
  const [fBits, fScalars, fAction, fReward, fTemp, fFlags] = expected.fields as [
    SampleField, SampleField, SampleField, SampleField, SampleField, SampleField,
  ];
  const samples: Sample[] = [];
  for (let i = 0; i < count; i++) {
    const base = start + i * header.recordSize;
    const scalars = new Float32Array(PACKED_SCALARS);
    for (let k = 0; k < PACKED_SCALARS; k++) scalars[k] = view.getFloat32(base + fScalars.offset + 4 * k, true);
    samples.push({
      bits: bytes.slice(base + fBits.offset, base + fBits.offset + fBits.count),
      scalars,
      action: view.getInt16(base + fAction.offset, true),
      reward: view.getInt8(base + fReward.offset),
      temperature: view.getFloat32(base + fTemp.offset, true),
      flags: view.getUint8(base + fFlags.offset),
    });
  }
  return { header, samples };
}
