import { applyAction, boardSize } from '@go-life/engine';
import type { Action, GameState } from '@go-life/engine';
import {
  Mulberry32,
  buildAfterstateValueModel,
  buildPolicyValueModel,
  chooseEvoMove,
  chooseLookaheadMove,
  chooseRlMove,
  type AfterstateValueManifest,
  type AfterstateValueModel,
  type HeuristicManifest,
  type LoadedModel,
  type MoveResult,
  type PolicyValueManifest,
  type PolicyValueModel,
} from '@go-life/learned';
import { bobBestAction } from '../bob';
import type { LearnedPlayerId } from '../players';
import type { AIResponse, FallbackReason, Rng } from '../search';
import type { ModelRegistry } from './modelRegistry';

const PASS: Action = { type: 'pass' };

/** Result of a model move: an action, or a request to use the fallback player (all scores non-finite). */
export type ChooserResult = Action | { kind: 'fallback'; reason?: FallbackReason };

/**
 * Picks a move with a loaded model. May throw; the caller then uses the fallback player.
 */
export type LearnedChooser = (
  player: LearnedPlayerId,
  state: GameState,
  model: LoadedModel,
  seed: number,
) => ChooserResult;

export interface LearnedDeps {
  /** Seeded generator factory, `createRng` from `search.ts`. Passed in to avoid an import cycle. */
  createRng: (seed: number) => Rng;
  /** Defaults to {@link defaultChooser}. */
  chooser?: LearnedChooser;
}

const networks = new WeakMap<Float32Array, PolicyValueModel>();
const afterstateNetworks = new WeakMap<Float32Array, AfterstateValueModel>();

/** Network for a loaded policy-value RL Bot model, built once per weights buffer. */
function networkFor(manifest: PolicyValueManifest, weights: Float32Array): PolicyValueModel {
  let net = networks.get(weights);
  if (!net) {
    net = buildPolicyValueModel(manifest, weights);
    networks.set(weights, net);
  }
  return net;
}

/** Network for a loaded afterstate-value RL Bot model, built once per weights buffer. */
function afterstateNetworkFor(manifest: AfterstateValueManifest, weights: Float32Array): AfterstateValueModel {
  let net = afterstateNetworks.get(weights);
  if (!net) {
    net = buildAfterstateValueModel(manifest, weights);
    afterstateNetworks.set(weights, net);
  }
  return net;
}

/** Runs the real inference code for the player. Throws on any internal error. */
export const defaultChooser: LearnedChooser = (player, state, model, seed) => {
  const rng = new Mulberry32(seed);
  let res: MoveResult;
  if (player === 'rl-bot') {
    if (model.manifest.kind === 'afterstate-value') {
      const manifest = model.manifest;
      res = chooseLookaheadMove(state, afterstateNetworkFor(manifest, model.weights), manifest, rng);
    } else {
      const manifest = model.manifest as PolicyValueManifest;
      res = chooseRlMove(state, networkFor(manifest, model.weights), manifest, rng);
    }
  } else {
    res = chooseEvoMove(state, model.weights, model.manifest as HeuristicManifest, rng);
  }
  return res.kind === 'action' ? res.action : { kind: 'fallback', reason: 'non-finite' };
};
function isFallback(r: ChooserResult): r is { kind: 'fallback'; reason?: FallbackReason } {
  return (r as { kind?: unknown }).kind === 'fallback';
}

/** Move for a learned player. Falls back to Bob's move (same call and seed as Bob) with a report. */
export function learnedAction(
  player: LearnedPlayerId,
  state: GameState,
  seed: number,
  registry: ModelRegistry,
  deps: LearnedDeps,
): AIResponse {
  if (state.status !== 'playing') return { action: PASS };

  const size = boardSize(state.board);
  const fallback = (reason: FallbackReason): AIResponse => ({
    action: bobBestAction(state, { rng: deps.createRng(seed) }),
    fallback: { player, reason, size },
  });

  const status = registry.peek(player);
  if (status.state === 'failed') return fallback(status.reason);
  if (status.state !== 'ready') return fallback('not-loaded');

  const model = status.model;
  if (!model.manifest.supportedSizes.includes(size)) return fallback('unsupported-size');

  let result: ChooserResult;
  try {
    result = (deps.chooser ?? defaultChooser)(player, state, model, seed);
  } catch {
    return fallback('internal-error');
  }
  if (isFallback(result)) return fallback(result.reason ?? 'non-finite');

  try {
    if (!applyAction(state, result).ok) return fallback('internal-error');
  } catch {
    return fallback('internal-error');
  }
  return { action: result };
}
