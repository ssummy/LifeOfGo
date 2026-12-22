/**
 * Evaluation report (Requirements 15.5, 15.7, 15.10, 15.12, 16.1, 16.3): JSON and Markdown forms.
 * The report records the model checksum, the Reference_Machine, the latency benchmark, and for each
 * matchup the counts, the 95% interval, the bars and whether each bar is met.
 */
import { barFor, meetsMin, meetsTarget } from './bars';
import type { LearnedId } from './bars';
import { parseAgentSpec } from './agents';
import type { PlayerLatency, ReferenceMachine } from './latency';
import type { MatchupResult } from './pool';

export const REPORT_FORMAT_VERSION = 1;

export interface ReportMatchup {
  /** Agent spec of the opponent, for example `uct-mcts@3000`. */
  opponent: string;
  /** Opponent name without a budget, for example `uct-mcts`. */
  opponentId: string;
  /** UCT MCTS time budget used; present only for UCT matchups (Requirement 15.10). */
  uctBudgetMs?: number;
  games: number;
  wins: number;
  losses: number;
  draws: number;
  winRate: number;
  ci95: [number, number];
  /** Games that stopped at the maximum turn count and were scored with `scoreArea`. */
  truncated: number;
  wallClockSeconds: number;
  /** Null when the opponent has no bar (the other learned player). */
  minBar: number | null;
  targetBar: number | null;
  meetsMin: boolean | null;
  meetsTarget: boolean | null;
}

export interface MissedMatchup {
  opponent: string;
  games: number;
  winRate: number;
  ci95: [number, number];
  minBar: number;
}

export interface EvalReport {
  formatVersion: 1;
  player: LearnedId;
  /** SHA-256 of the weight file that was evaluated (the manifest checksum). */
  modelSha256: string;
  progress: { unit: 'iteration' | 'generation'; count: number; trainingSeconds: number };
  referenceMachine: ReferenceMachine;
  board: { size: number; maxTurns: number };
  seed: number;
  latency: PlayerLatency | null;
  matchups: ReportMatchup[];
  /** Matchups with a minimum bar that were missed (Requirement 16.3). */
  missed: MissedMatchup[];
  totalWallClockSeconds: number;
}

export interface ReportInput {
  player: LearnedId;
  modelSha256: string;
  progress: EvalReport['progress'];
  referenceMachine: ReferenceMachine;
  board: EvalReport['board'];
  seed: number;
  latency: PlayerLatency | null;
  matchups: readonly MatchupResult[];
}

/** One report row from a played matchup. */
export function reportMatchup(player: LearnedId, r: MatchupResult): ReportMatchup {
  const parsed = parseAgentSpec(r.spec.opponent);
  const bar = barFor(player, parsed.kind);
  const { stats } = r;
  return {
    opponent: r.spec.opponent,
    opponentId: parsed.kind,
    ...(parsed.kind === 'uct-mcts' ? { uctBudgetMs: parsed.budgetMs } : {}),
    games: stats.games,
    wins: stats.wins,
    losses: stats.losses,
    draws: stats.draws,
    winRate: stats.winRate,
    ci95: [stats.ci95[0], stats.ci95[1]],
    truncated: r.truncated,
    wallClockSeconds: r.wallClockSeconds,
    minBar: bar ? bar.min : null,
    targetBar: bar ? bar.target : null,
    meetsMin: bar ? meetsMin(stats.winRate, bar) : null,
    meetsTarget: bar ? meetsTarget(stats.winRate, bar) : null,
  };
}

export function buildReport(input: ReportInput): EvalReport {
  const matchups = input.matchups.map((m) => reportMatchup(input.player, m));
  const missed: MissedMatchup[] = matchups
    .filter((m) => m.meetsMin === false && m.minBar !== null)
    .map((m) => ({ opponent: m.opponent, games: m.games, winRate: m.winRate, ci95: m.ci95, minBar: m.minBar as number }));
  return {
    formatVersion: REPORT_FORMAT_VERSION,
    player: input.player,
    modelSha256: input.modelSha256,
    progress: input.progress,
    referenceMachine: input.referenceMachine,
    board: input.board,
    seed: input.seed,
    latency: input.latency,
    matchups,
    missed,
    totalWallClockSeconds: matchups.reduce((s, m) => s + m.wallClockSeconds, 0),
  };
}

export function serializeReport(report: EvalReport): string {
  return `${JSON.stringify(report, null, 2)}\n`;
}

/** Parses a report; throws an `Error` naming the problem when the text is not a report of this format. */
export function parseReport(text: string): EvalReport {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch (e) {
    throw new Error(`report is not valid JSON: ${(e as Error).message}`);
  }
  const r = raw as Partial<EvalReport> | null;
  if (typeof r !== 'object' || r === null) throw new Error('report must be a JSON object');
  if (r.formatVersion !== REPORT_FORMAT_VERSION) throw new Error(`unsupported report formatVersion ${String(r.formatVersion)}`);
  if (r.player !== 'rl-bot' && r.player !== 'evo-bot') throw new Error('report.player must be rl-bot or evo-bot');
  if (typeof r.modelSha256 !== 'string' || !/^[0-9a-f]{64}$/.test(r.modelSha256)) throw new Error('report.modelSha256 must be 64 lowercase hex characters');
  if (!Array.isArray(r.matchups)) throw new Error('report.matchups must be an array');
  for (const m of r.matchups) {
    if (
      typeof m !== 'object' ||
      m === null ||
      typeof m.opponent !== 'string' ||
      typeof m.opponentId !== 'string' ||
      typeof m.winRate !== 'number' ||
      typeof m.games !== 'number'
    ) {
      throw new Error('report.matchups holds an invalid entry');
    }
  }
  if (r.latency !== null && (typeof r.latency !== 'object' || typeof r.latency?.p95Ms !== 'number' || typeof r.latency.budgetMs !== 'number')) {
    throw new Error('report.latency must be null or a latency result');
  }
  return r as EvalReport;
}

const pct = (x: number): string => `${(x * 100).toFixed(1)}%`;
const yesNo = (b: boolean | null): string => (b === null ? 'n/a' : b ? 'yes' : 'no');

/** Markdown rendering of the report. */
export function renderMarkdown(report: EvalReport): string {
  const L: string[] = [];
  L.push(`# Evaluation report: ${report.player}`, '');
  L.push(`- Model SHA-256: \`${report.modelSha256}\``);
  L.push(`- Training progress: ${report.progress.count} ${report.progress.unit}s, ${report.progress.trainingSeconds} s`);
  L.push(`- Board: ${report.board.size}x${report.board.size}, maximum turns ${report.board.maxTurns}, seed ${report.seed}`);
  const rm = report.referenceMachine;
  L.push(`- Reference machine: ${rm.cpu}, ${rm.logicalCores} logical cores, Node ${rm.node}, ${rm.os}`);
  L.push(`- Total wall-clock time: ${report.totalWallClockSeconds.toFixed(1)} s`, '');
  L.push('## Latency', '');
  if (report.latency) {
    const l = report.latency;
    L.push(`Median ${l.medianMs.toFixed(2)} ms, 95th percentile ${l.p95Ms.toFixed(2)} ms, budget ${l.budgetMs} ms (${l.samples} samples). ${l.overBudget ? '**Over budget.**' : 'Within budget.'}`, '');
  } else {
    L.push('No latency benchmark was recorded.', '');
  }
  L.push('## Matchups', '');
  L.push('| Opponent | UCT budget | Games | Wins | Losses | Draws | Win rate | 95% interval | Min bar | Min met | Target bar | Target met | Seconds |');
  L.push('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |');
  for (const m of report.matchups) {
    L.push(
      `| ${m.opponentId} | ${m.uctBudgetMs !== undefined ? `${m.uctBudgetMs} ms` : '-'} | ${m.games} | ${m.wins} | ${m.losses} | ${m.draws} | ${pct(m.winRate)} | ${pct(m.ci95[0])} to ${pct(m.ci95[1])} | ${m.minBar === null ? '-' : pct(m.minBar)} | ${yesNo(m.meetsMin)} | ${m.targetBar === null ? '-' : pct(m.targetBar)} | ${yesNo(m.meetsTarget)} | ${m.wallClockSeconds.toFixed(1)} |`,
    );
  }
  L.push('');
  if (report.missed.length > 0) {
    L.push('## Missed minimum bars', '');
    for (const m of report.missed) {
      L.push(`- ${m.opponent}: win rate ${pct(m.winRate)} (95% interval ${pct(m.ci95[0])} to ${pct(m.ci95[1])}, ${m.games} games), minimum bar ${pct(m.minBar)}`);
    }
    L.push('');
  }
  return `${L.join('\n')}\n`;
}
