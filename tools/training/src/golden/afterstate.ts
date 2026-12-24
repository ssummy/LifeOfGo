/**
 * Afterstate golden vectors (design section 11, Requirements 24.1, 29.1).
 *
 * Per case: the Candidate_Set of `evoCandidates` (radius, cap), and for every candidate placement and for pass
 * the afterstate of the Engine: its packed `enc-v1` encoding, the SHA-256 of its expanded tensor bytes (the
 * expanded tensor is a pure function of the packed one, so the hash keeps the file small), the terminal flag
 * and the result. Sizes 9 and 19, plies before, at and after the life activation turn, both colors to move,
 * and one position after a pass in which a second pass ends the game.
 */
import { DEFAULT_CONFIG, applyAction, newGame } from '@go-life/engine';
import type { Action, GameState } from '@go-life/engine';
import {
  buildAfterstateValueModel,
  deriveSeed,
  encodePacked,
  evoCandidates,
  expandPacked,
  exportArtifact,
  makeFixtureAfterstateNetwork,
  memorySource,
  sha256Hex,
  ENC_V1_VERSION,
} from '@go-life/learned';
import type { AfterstateValueManifest, AfterstateValueModel } from '@go-life/learned';
import { libraryGameConfig } from '../openings/generate';
import { proliferatorPrefix } from './openings';

export const AFTERSTATE_SEED = 27182818;
export const AFTERSTATE_RADIUS = 2;
export const AFTERSTATE_CAP = 12;
/** Plies around the activation turn (15): 14 and 16 are Black to move, 15 and 17 White. */
const PLIES = [14, 15, 16, 17];

const hex = (b: Uint8Array): string => Array.from(b, (x) => x.toString(16).padStart(2, '0')).join('');

function replay(size: 9 | 19, moves: number[]): GameState {
  let state = newGame(libraryGameConfig(size));
  for (const m of moves) {
    const r = applyAction(state, m < 0 ? { type: 'pass' } : { type: 'place', point: m });
    if (!r.ok) throw new Error(`golden afterstates: replay rejected an action (${r.reason})`);
    state = r.state;
  }
  return state;
}

interface AfterstateEntry {
  /** Point index, or -1 for pass. */
  action: number;
  legal: boolean;
  terminal?: boolean;
  /** `winner` and `reason` of the Engine result when terminal. */
  result?: { winner: string; reason: string };
  toMove?: string;
  packed?: { bits: string; scalars: number[] };
  expandedSha256?: string;
  /** Value of the fixture network for the player to move in the afterstate; set for legal, non-terminal afterstates. */
  value?: number;
}

function afterstate(state: GameState, action: Action, model: AfterstateValueModel): AfterstateEntry {
  const id = action.type === 'place' ? action.point : -1;
  const r = applyAction(state, action);
  if (!r.ok) return { action: id, legal: false };
  const next = r.state;
  const packed = encodePacked(next);
  const expanded = expandPacked(packed);
  const entry: AfterstateEntry = {
    action: id,
    legal: true,
    terminal: next.status === 'ended',
    toMove: next.toMove,
    packed: { bits: hex(packed.bits), scalars: Array.from(packed.scalars) },
    expandedSha256: sha256Hex(new Uint8Array(expanded.buffer, expanded.byteOffset, expanded.byteLength)),
  };
  if (next.status !== 'ended') entry.value = model.forward(expanded, next.config.size);
  if (next.status === 'ended' && next.result) entry.result = { winner: next.result.winner, reason: next.result.reason };
  return entry;
}

/** Seed and shape of the fixture afterstate-value network. */
const VALUE_NET = { blocks: 1, channels: 8, hidden: 16, seed: AFTERSTATE_SEED } as const;

const f32Hex = (a: Float32Array): string => hex(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));

/** Fixture afterstate-value artifact (folded weights, manifest, artifact bytes) and its forward model. */
async function buildValueNet(): Promise<{ valueNet: unknown; model: AfterstateValueModel }> {
  const net = makeFixtureAfterstateNetwork(VALUE_NET);
  const sink = memorySource();
  const manifest = (await exportArtifact(sink, {
    manifest: {
      kind: 'afterstate-value',
      player: 'rl-bot',
      supportedSizes: [9, 13, 19],
      seed: AFTERSTATE_SEED,
      trainedAt: '2024-01-01T00:00:00.000Z',
      progress: { unit: 'iteration', count: 0, trainingSeconds: 0 },
      encodingVersion: ENC_V1_VERSION,
      layers: net.layers,
      search: { radius: AFTERSTATE_RADIUS, maxCandidates: AFTERSTATE_CAP },
      policy: { passMinTurn: 0 },
      valuePerspective: 'to-move-negated',
    },
    weights: net.weights,
  })) as AfterstateValueManifest;
  const weightBytes = await sink.readBytes('weights.bin');
  const manifestBytes = await sink.readBytes('manifest.json');
  const valueNet = {
    network: { ...VALUE_NET, layers: net.layers },
    weights: f32Hex(net.weights),
    weightBytes: weightBytes.length,
    weightsSha256: sha256Hex(weightBytes),
    manifest,
    manifestSha256: sha256Hex(manifestBytes),
    manifestBytes: manifestBytes.length,
  };
  return { valueNet, model: buildAfterstateValueModel(manifest, net.weights) };
}

/** Builds the content of `afterstate.json`. */
export async function buildAfterstates(): Promise<unknown> {
  const { valueNet, model } = await buildValueNet();
  const cases: unknown[] = [];
  for (const size of [9, 19] as const) {
    const prefix = proliferatorPrefix(size, deriveSeed(AFTERSTATE_SEED, size, 0), 20);
    const prefixes: { kind: string; moves: number[] }[] = PLIES.map((ply) => ({ kind: 'ply', moves: prefix.slice(0, ply) }));
    prefixes.push({ kind: 'after-pass', moves: [...prefix.slice(0, 20), -1] });
    for (const p of prefixes) {
      const state = replay(size, p.moves);
      const cands = evoCandidates(state.board, AFTERSTATE_RADIUS, AFTERSTATE_CAP);
      const actions: Action[] = [...cands.map((point): Action => ({ type: 'place', point })), { type: 'pass' }];
      cases.push({
        kind: p.kind,
        size,
        moves: p.moves,
        board: Array.from(state.board).join(''),
        toMove: state.toMove,
        turnNumber: state.turnNumber,
        consecutivePasses: state.consecutivePasses,
        radius: AFTERSTATE_RADIUS,
        cap: AFTERSTATE_CAP,
        candidates: cands,
        afterstates: actions.map((a) => afterstate(state, a, model)),
      });
    }
  }
  return { lifeActivationTurn: DEFAULT_CONFIG.lifeActivationTurn, seed: AFTERSTATE_SEED, valueNet, cases };
}
