/**
 * Golden vector generator (design section 8.2).
 *
 * `npm run golden` writes `tools/training/fixtures/golden/`. `npm run golden:check`
 * regenerates into a temp directory and compares bytes with the committed files.
 * Uses only the TypeScript Engine and `@go-life/learned`. Deterministic: fixed seeds,
 * canonical JSON with sorted keys.
 */
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { DEFAULT_CONFIG, applyAction, newGame } from '@go-life/engine';
import type { GameState } from '@go-life/engine';
import {
  ENC_V1_VERSION,
  PACKED_LAYOUT,
  buildPolicyValueModel,
  encodePacked,
  expandPacked,
  exportArtifact,
  makeFixtureNetwork,
  memorySource,
  sha256Hex,
  utf8Encode,
} from '@go-life/learned';
import type { PolicyValueManifest } from '@go-life/learned';
import { buildCases, stateFromSpec } from './cases';
import type { CaseSize, RecordedCase } from './cases';
import { GAMES_SEED, buildGames } from './games';
import { buildAfterstates } from './afterstate';
import { buildOpenings } from './openings';
import type { GoldenGame } from './games';

export const GENERATOR_VERSION = 1;
/** Seed of the fixture network in `artifact.json`. */
export const ARTIFACT_SEED = 424242;
/** Encoder positions per board size (3 sizes give about 120). */
const ENCODER_POSITIONS_PER_SIZE = 40;
const ENCODER_CASES_PER_SIZE = 10;

export const GOLDEN_FILES = ['meta.json', 'cases.json', 'games.json', 'encoder.json', 'artifact.json', 'openings.json', 'afterstate.json'] as const;

const HERE = dirname(fileURLToPath(import.meta.url));
export const FIXTURE_DIR = join(HERE, '..', '..', 'fixtures', 'golden');
const ENGINE_SRC = join(HERE, '..', '..', '..', '..', 'packages', 'engine', 'src');

/** JSON with sorted object keys, compact, ending with a newline. */
export function canonicalJson(value: unknown): string {
  const sort = (v: unknown): unknown => {
    if (Array.isArray(v)) return v.map(sort);
    if (v && typeof v === 'object') {
      const o = v as Record<string, unknown>;
      const out: Record<string, unknown> = {};
      for (const k of Object.keys(o).sort()) if (o[k] !== undefined) out[k] = sort(o[k]);
      return out;
    }
    return v;
  };
  return `${JSON.stringify(sort(value))}\n`;
}

const hex = (b: Uint8Array): string => Array.from(b, (x) => x.toString(16).padStart(2, '0')).join('');
const f32Hex = (a: Float32Array): string => hex(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));

/** Hash over the engine source files (names and contents, line endings normalized). */
export function computeEngineVersion(): string {
  const names = readdirSync(ENGINE_SRC)
    .filter((n) => n.endsWith('.ts') && !n.endsWith('.test.ts'))
    .sort();
  const parts = names.map((n) => `${n}\n${readFileSync(join(ENGINE_SRC, n), 'utf8').replace(/\r\n/g, '\n')}\n`);
  return sha256Hex(utf8Encode(parts.join('')));
}

interface EncoderEntry {
  size: number;
  board: string;
  toMove: string;
  turnNumber: number;
  lifeActivationTurn: number;
  consecutivePasses: number;
  packed: { bits: string; scalars: number[] };
  expanded: string;
}

function encodeEntry(state: GameState): EncoderEntry {
  const packed = encodePacked(state);
  return {
    size: state.config.size,
    board: Array.from(state.board).join(''),
    toMove: state.toMove,
    turnNumber: state.turnNumber,
    lifeActivationTurn: state.config.lifeActivationTurn,
    consecutivePasses: state.consecutivePasses,
    packed: { bits: hex(packed.bits), scalars: Array.from(packed.scalars) },
    expanded: f32Hex(expandPacked(packed)),
  };
}

/** The state of a game after `ply` actions. */
function stateAtPly(game: GoldenGame, ply: number): GameState {
  let state = newGame(game.config);
  for (let i = 0; i < ply; i++) {
    const r = applyAction(state, game.actions[i]!);
    if (!r.ok) throw new Error(`${game.name}: replay rejected action ${i}`);
    state = r.state;
  }
  return state;
}

function buildEncoderStates(cases: RecordedCase[], games: GoldenGame[]): GameState[] {
  const states: GameState[] = [];
  for (const size of [9, 13, 19] as CaseSize[]) {
    const sizeCases = cases.filter((c) => c.config.size === size);
    for (let i = 0; i < ENCODER_CASES_PER_SIZE; i++) {
      states.push(stateFromSpec(sizeCases[Math.floor((i * sizeCases.length) / ENCODER_CASES_PER_SIZE)]!));
    }
    const sizeGames = games.filter((g) => g.config.size === size);
    const n = ENCODER_POSITIONS_PER_SIZE - ENCODER_CASES_PER_SIZE;
    for (let i = 0; i < n; i++) {
      const game = sizeGames[Math.floor((i * sizeGames.length) / n)]!;
      const ply = (i * 37 + 11) % (game.actions.length + 1);
      states.push(stateAtPly(game, ply));
    }
  }
  return states;
}

async function buildArtifact(positions: GameState[]): Promise<unknown> {
  const net = makeFixtureNetwork({ blocks: 1, channels: 8, seed: ARTIFACT_SEED });
  const sink = memorySource();
  const manifest = (await exportArtifact(sink, {
    manifest: {
      kind: 'policy-value',
      player: 'rl-bot',
      supportedSizes: [9, 13, 19],
      seed: ARTIFACT_SEED,
      trainedAt: '2024-01-01T00:00:00.000Z',
      progress: { unit: 'iteration', count: 0, trainingSeconds: 0 },
      encodingVersion: ENC_V1_VERSION,
      layers: net.layers,
      policy: { passMinTurn: 0 },
    },
    weights: net.weights,
  })) as PolicyValueManifest;
  const weightBytes = await sink.readBytes('weights.bin');
  const manifestBytes = await sink.readBytes('manifest.json');
  const model = buildPolicyValueModel(manifest, net.weights);
  const outputs = [9, 13, 19].map((size) => {
    const state = positions.find((p) => p.config.size === size && p.turnNumber > 1) ?? positions.find((p) => p.config.size === size)!;
    const input = expandPacked(encodePacked(state));
    const out = model.forward(input, size, { value: true });
    return {
      size,
      board: Array.from(state.board).join(''),
      toMove: state.toMove,
      turnNumber: state.turnNumber,
      lifeActivationTurn: state.config.lifeActivationTurn,
      consecutivePasses: state.consecutivePasses,
      input: f32Hex(input),
      logits: Array.from(out.logits),
      pass: out.pass,
      value: out.value,
    };
  });
  return {
    network: { blocks: 1, channels: 8, seed: ARTIFACT_SEED, layers: net.layers },
    weights: f32Hex(net.weights),
    weightBytes: weightBytes.length,
    weightsSha256: sha256Hex(weightBytes),
    manifest,
    manifestSha256: sha256Hex(manifestBytes),
    manifestBytes: manifestBytes.length,
    artifactBytes: manifestBytes.length + weightBytes.length,
    outputs,
  };
}

/** Builds every golden file as text. */
export async function buildGoldenFiles(): Promise<Record<(typeof GOLDEN_FILES)[number], string>> {
  const cases = buildCases();
  const games = buildGames();
  const states = buildEncoderStates(cases, games);
  const encoder = states.map(encodeEntry);
  const artifact = await buildArtifact(states);
  const engineVersion = computeEngineVersion();
  const openings = buildOpenings(engineVersion);
  const meta = {
    engineVersion,
    encodingVersion: ENC_V1_VERSION,
    packedLayout: PACKED_LAYOUT,
    generatorVersion: GENERATOR_VERSION,
    seed: GAMES_SEED,
    boardSizes: [9, 13, 19],
    counts: { cases: cases.length, games: games.length, encoderPositions: encoder.length },
    defaultConfig: { ...DEFAULT_CONFIG },
  };
  return {
    'meta.json': canonicalJson(meta),
    'cases.json': canonicalJson(cases),
    'games.json': canonicalJson(games),
    'encoder.json': canonicalJson(encoder),
    'artifact.json': canonicalJson(artifact),
    'openings.json': canonicalJson(openings),
    'afterstate.json': canonicalJson(await buildAfterstates()),
  };
}

/** Writes the golden files into `dir`. */
export async function writeGolden(dir: string): Promise<void> {
  const files = await buildGoldenFiles();
  mkdirSync(dir, { recursive: true });
  for (const name of GOLDEN_FILES) writeFileSync(join(dir, name), files[name], 'utf8');
}

/** Regenerates into a temp directory and compares bytes with `committedDir`. Returns the differing files. */
export async function checkGolden(committedDir: string = FIXTURE_DIR): Promise<string[]> {
  const tmp = mkdtempSync(join(tmpdir(), 'golden-check-'));
  try {
    await writeGolden(tmp);
    const bad: string[] = [];
    for (const name of GOLDEN_FILES) {
      let committed: Buffer | null = null;
      try {
        committed = readFileSync(join(committedDir, name));
      } catch {
        committed = null;
      }
      if (!committed || !committed.equals(readFileSync(join(tmp, name)))) bad.push(name);
    }
    return bad;
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

async function main(): Promise<void> {
  if (process.argv.includes('--check')) {
    const bad = await checkGolden();
    if (bad.length > 0) {
      console.error(`Golden files out of date: ${bad.join(', ')}. Run "npm run golden -w tools/training" and commit the result.`);
      process.exit(1);
    }
    console.log('Golden files are up to date.');
    return;
  }
  await writeGolden(FIXTURE_DIR);
  console.log(`Wrote golden files to ${FIXTURE_DIR}`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}
