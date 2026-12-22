/** Identifiers for the available computer players. */
export type PlayerId = 'uct-mcts' | 'do-better-bob' | 'proliferator' | 'rl-bot' | 'evo-bot';

export const PLAYER_IDS: readonly PlayerId[] = [
  'uct-mcts',
  'do-better-bob',
  'proliferator',
  'rl-bot',
  'evo-bot',
];

/** Players whose moves come from a loaded model artifact. */
export type LearnedPlayerId = 'rl-bot' | 'evo-bot';

export const LEARNED_PLAYER_IDS: readonly LearnedPlayerId[] = ['rl-bot', 'evo-bot'];

export function isLearnedPlayer(id: PlayerId): id is LearnedPlayerId {
  return (LEARNED_PLAYER_IDS as readonly string[]).includes(id);
}

export const DEFAULT_PLAYER: PlayerId = 'uct-mcts';

export const PLAYER_NAMES: Record<PlayerId, string> = {
  'uct-mcts': 'UCT MCTS',
  'do-better-bob': 'Do Better Bob',
  proliferator: 'Proliferator',
  'rl-bot': 'RL Bot',
  'evo-bot': 'Evo Bot',
};

/** Narrows an arbitrary value; anything else is not a PlayerId. */
export function isPlayerId(v: unknown): v is PlayerId {
  return typeof v === 'string' && (PLAYER_IDS as readonly string[]).includes(v);
}

/** Unknown, missing, or malformed ids resolve to DEFAULT_PLAYER. */
export function resolvePlayer(v: unknown): PlayerId {
  return isPlayerId(v) ? v : DEFAULT_PLAYER;
}
