import { applyAction } from '@go-life/engine';
import type { Action, GameState } from '@go-life/engine';
import { encodePacked, expandPacked } from '../encoding/enc-v1';
import type { AfterstateValueManifest } from '../artifact/manifest';
import { terminalScore } from '../heuristic/evaluator';
import type { AfterstateValueModel } from '../net/afterstateNet';
import { evoCandidates } from './evoMove';
import type { MoveResult } from './rlMove';
import { selectBest, type Rng } from './select';

const PASS: Action = { type: 'pass' };

/** Defaults for play, the exporter and the fixtures (Requirement 24 criterion 13). */
export const LOOKAHEAD_DEFAULT_MAX_CANDIDATES = 32;
export const LOOKAHEAD_DEFAULT_RADIUS = 2;

/**
 * Lookahead RL Bot move. Applies each Evo Bot candidate (and pass when `passMinTurn` is reached) with the Engine,
 * scores finished games by the terminal score and the others by the negated afterstate value (the network scores
 * the position for the player to move in it, which is the opponent), evaluates all non-terminal afterstates in
 * one batched call, and picks the best score with seeded tie-breaks. The input state is not modified.
 */
export function chooseLookaheadMove(
  state: GameState,
  model: AfterstateValueModel,
  manifest: AfterstateValueManifest,
  rng: Rng,
): MoveResult {
  if (state.status !== 'playing') return { kind: 'action', action: PASS };
  const size = state.config.size;
  const N = size * size;
  const me = state.toMove;

  const cands = evoCandidates(state.board, manifest.search.radius, manifest.search.maxCandidates);
  const accepted: number[] = []; // candidate ids (pass is N) accepted by the Engine
  const scores: number[] = [];
  const pendingIdx: number[] = []; // indices into `accepted` awaiting a value
  const pending: Float32Array[] = [];

  const consider = (id: number): void => {
    const action: Action = id === N ? PASS : { type: 'place', point: id };
    const r = applyAction(state, action);
    if (!r.ok) return;
    const t = terminalScore(r.state, me);
    accepted.push(id);
    if (t !== null) {
      scores.push(t);
      return;
    }
    scores.push(NaN);
    pendingIdx.push(accepted.length - 1);
    pending.push(expandPacked(encodePacked(r.state)));
  };

  for (const p of cands) consider(p);
  if (accepted.length === 0) return { kind: 'action', action: PASS }; // no legal placement: pass
  if (state.turnNumber >= manifest.policy.passMinTurn) consider(N);

  if (pending.length > 0) {
    const values = model.forwardBatch(pending, size);
    for (let k = 0; k < pending.length; k++) scores[pendingIdx[k]!] = -values[k]!;
  }

  const pick = selectBest(scores, accepted, () => true, rng);
  if (pick === null) return { kind: 'fallback', reason: 'non-finite' };
  return { kind: 'action', action: pick === N ? PASS : { type: 'place', point: pick } };
}
