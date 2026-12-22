/** Read access to the two files of a model artifact. Names are plain file names such as `manifest.json`. */
export interface ArtifactSource {
  readText(name: string): Promise<string>;
  readBytes(name: string): Promise<Uint8Array>;
}

/** Write access used by the exporter. */
export interface ArtifactSink {
  writeText(name: string, text: string): Promise<void>;
  writeBytes(name: string, bytes: Uint8Array): Promise<void>;
}

export interface MemorySource extends ArtifactSource, ArtifactSink {
  readonly files: Map<string, Uint8Array>;
}

/** UTF-8 encoding that needs no `TextEncoder` global. */
export function utf8Encode(text: string): Uint8Array {
  const bin = unescape(encodeURIComponent(text));
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/** UTF-8 decoding that needs no `TextDecoder` global. Throws on malformed input. */
export function utf8Decode(bytes: Uint8Array): string {
  let bin = '';
  for (let i = 0; i < bytes.length; i += 0x2000) {
    bin += String.fromCharCode(...bytes.subarray(i, Math.min(i + 0x2000, bytes.length)));
  }
  return decodeURIComponent(escape(bin));
}

/** In-memory artifact, for tests and tools. Missing files reject, like a failed fetch. */
export function memorySource(initial?: Record<string, string | Uint8Array>): MemorySource {
  const files = new Map<string, Uint8Array>();
  for (const [name, v] of Object.entries(initial ?? {})) {
    files.set(name, typeof v === 'string' ? utf8Encode(v) : new Uint8Array(v));
  }
  const get = (name: string): Uint8Array => {
    const f = files.get(name);
    if (!f) throw new Error(`file not found: ${name}`);
    return f;
  };
  return {
    files,
    readText: async (name) => utf8Decode(get(name)),
    readBytes: async (name) => new Uint8Array(get(name)),
    writeText: async (name, text) => {
      files.set(name, utf8Encode(text));
    },
    writeBytes: async (name, bytes) => {
      files.set(name, new Uint8Array(bytes));
    },
  };
}

interface FsPromises {
  readFile(path: string): Promise<Uint8Array>;
  writeFile(path: string, data: Uint8Array): Promise<void>;
  mkdir(path: string, opts: { recursive: boolean }): Promise<unknown>;
}

async function nodeFs(): Promise<FsPromises> {
  // Loaded lazily and by variable so that browser bundles never resolve the Node module.
  const spec = 'node:fs/promises';
  return (await import(/* @vite-ignore */ spec)) as FsPromises;
}

/** Artifact stored in a directory on disk (Node only). */
export function fsSource(dir: string): ArtifactSource & ArtifactSink {
  const path = (name: string): string => {
    if (/[\\/]/.test(name) || name.startsWith('.')) throw new Error(`invalid artifact file name: ${name}`);
    return `${dir.replace(/[\\/]+$/, '')}/${name}`;
  };
  return {
    readText: async (name) => utf8Decode(await (await nodeFs()).readFile(path(name))),
    readBytes: async (name) => new Uint8Array(await (await nodeFs()).readFile(path(name))),
    writeText: async (name, text) => {
      const fs = await nodeFs();
      await fs.mkdir(dir, { recursive: true });
      await fs.writeFile(path(name), utf8Encode(text));
    },
    writeBytes: async (name, bytes) => {
      const fs = await nodeFs();
      await fs.mkdir(dir, { recursive: true });
      await fs.writeFile(path(name), bytes);
    },
  };
}
