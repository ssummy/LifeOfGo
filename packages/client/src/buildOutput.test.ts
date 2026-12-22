import { existsSync, mkdtempSync, readdirSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { build } from 'vite';
import { SIZE_CAP_BYTES } from '@go-life/learned';

const clientRoot = resolve(fileURLToPath(new URL('..', import.meta.url)));
const publicModels = join(clientRoot, 'public', 'models');
const checkpointsDir = resolve(clientRoot, '..', '..', 'tools', 'training', 'checkpoints');
const PLAYER_IDS = Object.keys(SIZE_CAP_BYTES);

function listFiles(dir: string): string[] {
  if (!existsSync(dir)) return [];
  const out: string[] = [];
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) out.push(...listFiles(p));
    else out.push(p);
  }
  return out;
}

/** Player ids that ship a model directory in public/models. */
function shippedPlayers(): string[] {
  if (!existsSync(publicModels)) return [];
  return readdirSync(publicModels).filter((n) => statSync(join(publicModels, n)).isDirectory());
}

describe('model allowlist (public/models)', () => {
  it('contains only known player directories with manifest.json and weights.bin', () => {
    if (!existsSync(publicModels)) return; // nothing shipped yet
    const entries = readdirSync(publicModels);
    for (const name of entries) {
      expect(PLAYER_IDS, `unexpected entry ${name}`).toContain(name);
      const dir = join(publicModels, name);
      expect(statSync(dir).isDirectory()).toBe(true);
      expect(readdirSync(dir).sort()).toEqual(['manifest.json', 'weights.bin']);
    }
  });

  it('keeps each shipped model within its size cap', () => {
    for (const id of shippedPlayers()) {
      const dir = join(publicModels, id);
      const total = listFiles(dir).reduce((s, f) => s + statSync(f).size, 0);
      expect(total).toBeLessThanOrEqual(SIZE_CAP_BYTES[id as keyof typeof SIZE_CAP_BYTES]);
    }
  });
});

describe('client build output', () => {
  let outDir = '';
  let files: string[] = [];

  beforeAll(async () => {
    outDir = mkdtempSync(join(tmpdir(), 'golife-build-'));
    await build({
      root: clientRoot,
      logLevel: 'silent',
      build: { outDir, emptyOutDir: true },
    });
    files = listFiles(outDir).map((f) => relative(outDir, f).replace(/\\/g, '/'));
  }, 240_000);

  afterAll(() => {
    if (outDir) rmSync(outDir, { recursive: true, force: true });
  });

  it('contains manifest.json and weights.bin for each shipped player', () => {
    expect(files).toContain('index.html');
    for (const id of shippedPlayers()) {
      expect(files).toContain(`models/${id}/manifest.json`);
      expect(files).toContain(`models/${id}/weights.bin`);
    }
  });

  it('contains no Training_Checkpoint file', () => {
    const ckptFiles = existsSync(checkpointsDir)
      ? listFiles(checkpointsDir).map((f) => f.split(/[\\/]/).pop() as string)
      : [];
    for (const f of files) {
      expect(f).not.toMatch(/(^|\/)checkpoints?(\/|$)/i);
      expect(f).not.toMatch(/(^|\/)ckpt-/i);
      expect(f).not.toMatch(/(^|\/)(DONE|LATEST)$/);
      expect(f.startsWith('models/') ? f : '').toMatch(/^(|models\/[^/]+\/(manifest\.json|weights\.bin))$/);
    }
    // No file with the name of a real checkpoint file appears under models/.
    for (const name of new Set(ckptFiles)) {
      if (name === 'manifest.json' || name === 'weights.bin') continue;
      expect(files.filter((f) => f.startsWith('models/') && f.endsWith(`/${name}`))).toEqual([]);
    }
  });
});
