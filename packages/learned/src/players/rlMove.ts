import { applyAction } from '@go-life/engine';
import type { Action, GameState } from '@go-life/engine';
import { encodePacked, expandPacked } from '../encoding/enc-v1';
import type { PolicyValueManifest } from '../artifact/manifest';
import type { PolicyValueModel } from '../net/policyValueNet';
import { selectBest, type Rng } from './select';

/** Result of a learned move function. `fallback` means no finite legal score existed. */
export type MoveResult = { kind: 'action'; action: Action } | { kind: 'fallback'; reason: 'non-finite' };

const PASS: Action = { type: 'pass' };

interface Ranked {
  /** Candidate ids: board points, plus `N` for pass. */
  candidates: number[];
  scores: number[];
  passAllowed: boolean;
  N: number;
}

function rank(state: GameState, model: PolicyValueModel, manifest: PolicyValueManifest): Ranked {
  const size = state.config.size;
  const N = size * size;
  const input = expandPacked(encodePacked(state));
  const out = model.forward(input, size);
  const candidates: number[] = [];
  const scores: number[] = [];
  for (let p = 0; p < N; p++) {
    if (state.board[p] !== 0) continue; // occupied points never appear
    candidates.push(p);
    scores.push(out.logits[p]!);
  }
  const passAllowed = state.turnNumber >= manifest.policy.passMinTurn;
  if (passAllowed) {
    candidates.push(N);
    scores.push(out.pass);
  }
  return { candidates, scores, passAllowed, N };
}

function placeLegal(state: GameState, p: number): boolean {
  return applyAction(state, { type: 'place', point: p }).ok;
}

/**
 * Greedy RL Bot move: masked argmax over empty points (and pass from `passMinTurn`),
 * legality checked lazily, ties broken with `rng`. When no placement is legal, passes.
 */
export function chooseRlMove(
  state: GameState,
  model: PolicyValueModel,
  manifest: PolicyValueManifest,
  rng: Rng,
): MoveResult {
  if (state.status !== 'playing') return { kind: 'action', action: PASS };
  const { candidates, scores, N } = rank(state, model, manifest);
  const pick = selectBest(scores, candidates, (c) => c === N || placeLegal(state, c), rng);
  if (pick === null) {
    if (!scores.some((s) => Number.isFinite(s))) return { kind: 'fallback', reason: 'non-finite' };
    // Finite scores existed but no placement was legal and pass was not allowed.
    return { kind: 'action', action: PASS };
  }
  return { kind: 'action', action: pick === N ? PASS : { type: 'place', point: pick } };
}

/**
 * Self-play move: samples from softmax(logits / temperature) over the same masked candidate set.
 * An illegal sampled point is removed and the draw repeated, so the distribution equals the masked
 * softmax. Deterministic given the rng stream.
 */
export function sampleRlMove(
  state: GameState,
  model: PolicyValueModel,
  manifest: PolicyValueManifest,
  rng: Rng,
  temperature: number,
): MoveResult {
  if (state.status !== 'playing') return { kind: 'action', action: PASS };
  const { candidates, scores, N } = rank(state, model, manifest);
  const T = Math.max(temperature, 1e-3);
  let max = -Infinity;
  for (const s of scores) if (Number.isFinite(s) && s > max) max = s;
  if (max === -Infinity) return { kind: 'fallback', reason: 'non-finite' };

  const ids: number[] = [];
  const w: number[] = [];
  let total = 0;
  for (let i = 0; i < candidates.length; i++) {
    if (!Number.isFinite(scores[i]!)) continue;
    const x = Math.exp((scores[i]! - max) / T);
    ids.push(candidates[i]!);
    w.push(x);
    total += x;
  }
  while (ids.length > 0) {
    let r = rng.next() * total;
    let k = 0;
    while (k < ids.length - 1 && r >= w[k]!) {
      r -= w[k]!;
      k++;
    }
    const c = ids[k]!;
    if (c === N) return { kind: 'action', action: PASS };
    if (placeLegal(state, c)) return { kind: 'action', action: { type: 'place', point: c } };
    total -= w[k]!;
    ids.splice(k, 1);
    w.splice(k, 1);
  }
  return { kind: 'action', action: PASS };
}
