import { DEFAULT_CONFIG, validateConfig } from '@go-life/engine';
import type { GameConfig, GameResult, ScoreBreakdown, Team } from '@go-life/engine';

const teamName = (t: Team): string => (t === 'black' ? 'Black' : 'White');

/** User-facing text for a rejected action (2.4, 7.3). Accepts engine reasons and controller reasons. */
export function rejectionMessage(reason: string): string {
  switch (reason) {
    case 'occupied':
      return 'That point already holds a stone.';
    case 'suicide':
      return 'That move would leave your stone group with no liberties (suicide is not allowed).';
    case 'repetition':
      return 'That move repeats an earlier position, which is not allowed.';
    case 'out-of-bounds':
      return 'That point is outside the board.';
    case 'game-over':
      return 'The game has ended.';
    case 'not-your-turn':
      return 'It is not your turn.';
    case 'not-seated':
      return 'You have not joined a game yet.';
    case 'not-connected':
      return 'Not connected to the server.';
    case 'spectator':
      return 'Spectators cannot play.';
    default:
      return `Move rejected: ${reason}.`;
  }
}

export interface ScoreRow {
  team: Team;
  stones: number;
  area: number;
  komi: number;
  total: number;
}

export interface ResultView {
  /** One-line outcome, e.g. "White wins by resignation." */
  headline: string;
  /** Present only when the game ended by passes (6.5). */
  rows: ScoreRow[];
}

const row = (team: Team, s: ScoreBreakdown): ScoreRow => ({
  team,
  stones: s.stones,
  area: s.area,
  komi: s.komi,
  total: s.total,
});

/** Builds the end-of-game display model: winner, stones, area, komi, totals (6.5). */
export function resultView(result: GameResult): ResultView {
  const how =
    result.reason === 'resign'
      ? ' by resignation'
      : result.reason === 'disconnect'
        ? ' because the opponent disconnected'
        : '';
  const headline =
    result.winner === 'draw' ? 'The game is a draw.' : `${teamName(result.winner)} wins${how}.`;
  const rows = result.scores
    ? [row('black', result.scores.black), row('white', result.scores.white)]
    : [];
  return { headline, rows };
}

/** Raw text values of the config form. */
export interface ConfigFormValues {
  size: string;
  komi: string;
  lifeActivationTurn: string;
  borderRuleGraceTurns: string;
  repetitionRule: string;
}

export type ConfigField = keyof ConfigFormValues;

export type ConfigParse =
  | { ok: true; config: GameConfig }
  | { ok: false; errors: Partial<Record<ConfigField, string>> };

const toNumber = (s: string): number => (s.trim() === '' ? NaN : Number(s));

/**
 * Validates form text with the engine's `validateConfig` (13.3, 13.4). On error nothing is
 * applied: the caller keeps its previous config and shows the per-field messages.
 */
export function parseConfigForm(
  values: ConfigFormValues,
  previous: GameConfig = DEFAULT_CONFIG,
): ConfigParse {
  const r = validateConfig(
    {
      size: toNumber(values.size),
      komi: toNumber(values.komi),
      lifeActivationTurn: toNumber(values.lifeActivationTurn),
      borderRuleGraceTurns: toNumber(values.borderRuleGraceTurns),
      repetitionRule: values.repetitionRule,
    },
    previous,
  );
  if (r.ok) return r;
  const errors: Partial<Record<ConfigField, string>> = {};
  for (const e of r.errors) errors[e.field as ConfigField] ??= e.message;
  return { ok: false, errors };
}

export function configToFormValues(c: GameConfig): ConfigFormValues {
  return {
    size: String(c.size),
    komi: String(c.komi),
    lifeActivationTurn: String(c.lifeActivationTurn),
    borderRuleGraceTurns: String(c.borderRuleGraceTurns),
    repetitionRule: c.repetitionRule,
  };
}

export interface RulesSection {
  title: string;
  body: string;
}

/** Rules summary panel content (9.7). */
export function rulesSummary(activationTurn: number = DEFAULT_CONFIG.lifeActivationTurn): RulesSection[] {
  return [
    {
      title: 'Go captures',
      body: 'Place one stone per turn on an empty point, or pass. A group is stones of one color joined up, down, left or right. A group with no empty neighbor point (liberty) is removed. Your own move may not leave your group without liberties.',
    },
    {
      title: 'Life rules',
      body: 'Life looks at all 8 surrounding points. An empty point with exactly 3 stones of one color becomes that color (if both colors have exactly 3, it stays empty). A stone survives with 2 or 3 friendly neighbors and at most 3 neighbors in total. Otherwise it is removed.',
    },
    {
      title: 'Life activation turn',
      body: `Life starts on turn ${activationTurn}. Before that, only Go rules apply.`,
    },
    {
      title: 'Turn resolution',
      body: '1. Place a stone or pass. 2. Enemy groups with no liberties are captured. 3. One Life generation runs. 4. Groups with no liberties are captured, opponent first, then yours. 5. The other player moves. A move that repeats an earlier position is not allowed. Two passes in a row end the game. Area scoring counts stones plus empty regions bordered by one color only, plus komi for White.',
    },
  ];
}
