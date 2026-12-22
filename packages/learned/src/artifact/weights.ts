/** Encodes weights as little-endian Float32 bytes, independent of platform endianness. */
export function encodeWeights(weights: ArrayLike<number>): Uint8Array {
  const out = new Uint8Array(weights.length * 4);
  const view = new DataView(out.buffer);
  for (let i = 0; i < weights.length; i++) view.setFloat32(i * 4, weights[i] as number, true);
  return out;
}

/** Decodes little-endian Float32 bytes. Throws when the length is not a multiple of 4. */
export function decodeWeights(bytes: Uint8Array): Float32Array {
  if (bytes.byteLength % 4 !== 0) throw new Error(`weight byte length ${bytes.byteLength} is not a multiple of 4`);
  const n = bytes.byteLength / 4;
  const out = new Float32Array(n);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < n; i++) out[i] = view.getFloat32(i * 4, true);
  return out;
}
