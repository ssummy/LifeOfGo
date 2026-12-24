/**
 * Arena agents (design section 6). An agent maps `(state, seed)` to an Engine action.
 * `rl-bot` and `evo-bot` read their artifacts with `fsSource` through the shared loader, so the
 * Arena exercises the real load checks. A learned agent never falls back to Bob: any problem throws.
 */
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { boardSize } from '@go-life/engine';
import type { Action, GameState } from '@go-life/engine';
import {
  Mulberry32,
  SIZE_CAP_BYTES,
  buildAfterstateValueModel,
  buildPolicyValueModel,
  chooseEvoMove,
  chooseLookaheadMove,
  chooseRlMove,
  fsSource,
  loadArtifact,
} from '@go-life/learned';
import type {
  AfterstateValueManifest,
  HeuristicManifest,
  LearnedPlayerId,
  ModelKind,
  MoveResult,
  PolicyValueManifest,
} from '@go-life/learned';
import { bobBestAction } from '../../../../packages/client/src/ai/bob';
import { proliferatorBestAction } from '../../../../packages/client/src/ai/proliferator';
import { createRng, searchBestAction } from '../../../../packages/client/src/ai/search';

/** Default UCT MCTS time budget of the Arena (Requirement 15.9). */
export const DEFAULT_UCT_BUDGET_MS = 3000;

export type AgentSpec = 'do-better-bob' | 'proliferator' | 'rl-bot' | 'evo-bot' | `uct-mcts@${number}`;

export type ParsedAgentSpec =
  | { kind: 'uct-mcts'; budgetMs: number }
  | { kind: 'do-better-bob' | 'proliferator' | LearnedPlayerId };

/** Plays one move for the side to move. `seed` fully determines any randomness of the agent. */
export type Agent = (state: GameState, seed: number) => Action;

/** Builds the spec string of the UCT MCTS agent for a budget. */
export function uctSpec(budgetMs: number = DEFAULT_UCT_BUDGET_MS): AgentSpec {
  return `uct-mcts@${budgetMs}`;
}

/** Parses an agent spec; throws on an unknown name or a bad UCT budget. `uct-mcts` alone means the default budget. */
export function parseAgentSpec(spec: string): ParsedAgentSpec {
  if (spec === 'do-better-bob' || spec === 'proliferator' || spec === 'rl-bot' || spec === 'evo-bot') {
    return { kind: spec };
  }
  const m = /^uct-mcts(?:@(\d+))?$/.exec(spec);
  if (m) {
    const budgetMs = m[1] === undefined ? DEFAULT_UCT_BUDGET_MS : Number(m[1]);
    if (!Number.isSafeInteger(budgetMs) || budgetMs < 1) throw new Error(`invalid UCT budget in agent spec "${spec}"`);
    return { kind: 'uct-mcts', budgetMs };
  }
  throw new Error(`unknown agent spec "${spec}"`);
}

/** Directory with `<player>/manifest.json` and `weights.bin` that ships with the client. */
export const DEFAULT_MODELS_DIR = join(
  dirname(fileURLToPath(import.meta.url)),
  '..',
  '..',
  '..',
  '..',
  'packages',
  'client',
  'public',
  'models',
);

export interface AgentOptions {
  /** Directory that holds one sub-directory per learned player. */
  modelsDir?: string;
}

function checkSize(player: LearnedPlayerId, supported: readonly number[], state: GameState): void {
  const size = boardSize(state.board);
  if (!supported.includes(size)) throw new Error(`${player} does not support board size ${size}`);
}

function actionOf(player: LearnedPlayerId, res: MoveResult): Action {
  if (res.kind !== 'action') throw new Error(`${player} returned no finite move (${res.reason})`);
  return res.action;
}

/** Model kinds an owner may ship: rl-bot accepts both RL kinds, evo-bot only heuristic weights. */
export function learnedKinds(player: LearnedPlayerId): readonly ModelKind[] {
  return player === 'rl-bot' ? ['policy-value', 'afterstate-value'] : ['heuristic-weights'];
}

/** Loads a learned player's artifact through the shared loader and returns its agent. Rejects on any load failure. */
async function createLearnedAgent(player: LearnedPlayerId, modelsDir: string): Promise<Agent> {
  const dir = join(modelsDir, player);
  const res = await loadArtifact(fsSource(dir), {
    player,
    kind: learnedKinds(player),
    sizeCapBytes: SIZE_CAP_BYTES[player],
  });
  if (!res.ok) throw new Error(`cannot load ${player} from ${dir}: ${res.reason} (${res.detail})`);
  const { manifest, weights } = res.model;
  if (manifest.kind === 'afterstate-value') {
    const m: AfterstateValueManifest = manifest;
    const net = buildAfterstateValueModel(m, weights);
    return (state, seed) => {
      checkSize(player, m.supportedSizes, state);
      return actionOf(player, chooseLookaheadMove(state, net, m, new Mulberry32(seed)));
    };
  }
  if (manifest.kind === 'policy-value') {
    const m: PolicyValueManifest = manifest;
    const net = buildPolicyValueModel(m, weights);
    return (state, seed) => {
      checkSize(player, m.supportedSizes, state);
      return actionOf(player, chooseRlMove(state, net, m, new Mulberry32(seed)));
    };
  }
  const m: HeuristicManifest = manifest as HeuristicManifest;
  return (state, seed) => {
    checkSize(player, m.supportedSizes, state);
    return actionOf(player, chooseEvoMove(state, weights, m, new Mulberry32(seed)));
  };
}

/** Creates the agent for a spec. Only learned agents touch the file system. */
export async function createAgent(spec: string, options: AgentOptions = {}): Promise<Agent> {
  const parsed = parseAgentSpec(spec);
  switch (parsed.kind) {
    case 'uct-mcts': {
      const budgetMs = parsed.budgetMs;
      return (state, seed) => searchBestAction(state, { budgetMs, rng: createRng(seed) });
    }
    case 'do-better-bob':
      return (state, seed) => bobBestAction(state, { rng: createRng(seed) });
    case 'proliferator':
      return (state, seed) => proliferatorBestAction(state, { rng: createRng(seed) });
    case 'rl-bot':
    case 'evo-bot':
      return createLearnedAgent(parsed.kind, options.modelsDir ?? DEFAULT_MODELS_DIR);
  }
}
