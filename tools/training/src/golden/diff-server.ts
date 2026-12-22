/**
 * Differential test server (design section 8.3).
 *
 * Reads one JSON request per line from stdin: `{ "size": 9, "config": {...}, "actions": [...] }`
 * (`config` is optional and holds overrides of the Engine defaults). For every request it
 * prints one JSON line `{ "ok": true, "steps": [...] }` with `steps[0]` the initial position and
 * one entry per action: `accepted`, an optional `reason`, and the state snapshot after the
 * action (unchanged when the action was rejected) with its legal moves.
 * A malformed request prints `{ "ok": false, "error": "..." }`.
 */
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';
import { applyAction, legalMoves, newGame } from '@go-life/engine';
import type { Action, GameConfig, GameState } from '@go-life/engine';
import { snapshot } from './games';
import type { StateSnapshot } from './games';

export interface DiffRequest {
  size?: number;
  config?: Partial<GameConfig>;
  actions: Action[];
}

export interface DiffStep extends StateSnapshot {
  accepted: boolean;
  reason?: string;
}

export type DiffResponse = { ok: true; steps: DiffStep[] } | { ok: false; error: string };

function isAction(a: unknown): a is Action {
  if (typeof a !== 'object' || a === null) return false;
  const t = (a as { type?: unknown }).type;
  if (t === 'pass' || t === 'resign') return true;
  return t === 'place' && typeof (a as { point?: unknown }).point === 'number';
}

/** Replays the requested actions and returns the state after every prefix. */
export function runDiffRequest(req: DiffRequest): DiffResponse {
  if (!req || !Array.isArray(req.actions) || !req.actions.every(isAction)) {
    return { ok: false, error: 'actions must be an array of place, pass or resign actions' };
  }
  const overrides: Partial<GameConfig> = { ...req.config };
  if (req.size !== undefined) overrides.size = req.size as GameConfig['size'];
  let state: GameState;
  try {
    state = newGame(overrides);
  } catch (e) {
    return { ok: false, error: e instanceof Error ? e.message : String(e) };
  }
  let legal = legalMoves(state);
  const steps: DiffStep[] = [{ accepted: true, ...snapshot(state, legal) }];
  for (const action of req.actions) {
    const r = applyAction(state, action);
    if (r.ok) {
      state = r.state;
      legal = legalMoves(state);
      steps.push({ accepted: true, ...snapshot(state, legal) });
    } else {
      steps.push({ accepted: false, reason: r.reason, ...snapshot(state, legal) });
    }
  }
  return { ok: true, steps };
}

/** Handles one input line and returns the output line (without a newline). */
export function handleDiffLine(line: string): string {
  let req: DiffRequest;
  try {
    req = JSON.parse(line) as DiffRequest;
  } catch {
    return JSON.stringify({ ok: false, error: 'invalid JSON' } satisfies DiffResponse);
  }
  return JSON.stringify(runDiffRequest(req));
}

function main(): void {
  const rl = createInterface({ input: process.stdin });
  rl.on('line', (line) => {
    if (line.trim() === '') return;
    process.stdout.write(`${handleDiffLine(line)}\n`);
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
