/**
 * Finalize step (design section 6, Requirements 16.2, 16.3, 16.7): decides the manifest `experimental`
 * flag from an evaluation report and rewrites that field only.
 *
 *   tsx src/arena/finalize.ts --player rl-bot [--models-dir <dir>] [--report <file>]
 */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { fsSource, parseManifest, serializeManifest } from '@go-life/learned';
import type { ModelManifest } from '@go-life/learned';
import { DEFAULT_MODELS_DIR } from './agents';
import { barFor, meetsMin } from './bars';
import { parseReport } from './report';
import type { EvalReport } from './report';

/** Opponents whose minimum bar decides the flag. */
export const REQUIRED_OPPONENTS = ['uct-mcts', 'do-better-bob', 'proliferator'] as const;

/**
 * False only when the report belongs to this manifest (same checksum), every matchup against UCT MCTS,
 * Bob and Proliferator is present and meets its minimum bar, and the latency is within the budget.
 * True otherwise, including when there is no report.
 */
export function experimentalFromReport(
  report: EvalReport | null | undefined,
  manifest: Pick<ModelManifest, 'sha256'>,
): boolean {
  if (!report) return true;
  if (report.modelSha256 !== manifest.sha256) return true;
  if (!report.latency || report.latency.p95Ms > report.latency.budgetMs) return true;
  for (const opponent of REQUIRED_OPPONENTS) {
    const bar = barFor(report.player, opponent);
    const m = report.matchups.find((x) => x.opponentId === opponent);
    if (!bar || !m || m.games < 1 || !meetsMin(m.winRate, bar)) return true;
  }
  return false;
}

/** Reads the manifest in `dir`, sets `experimental` from the report and writes the manifest back. Nothing else changes. */
export async function finalizeManifest(dir: string, report: EvalReport | null): Promise<ModelManifest> {
  const src = fsSource(dir);
  const parsed = parseManifest(await src.readText('manifest.json'));
  if (!parsed.ok) throw new Error(`cannot parse ${join(dir, 'manifest.json')}: ${parsed.detail}`);
  const manifest: ModelManifest = { ...parsed.manifest, experimental: experimentalFromReport(report, parsed.manifest) };
  await src.writeText('manifest.json', serializeManifest(manifest));
  return manifest;
}

async function main(argv: readonly string[]): Promise<void> {
  let player: string | undefined;
  let modelsDir = DEFAULT_MODELS_DIR;
  let reportFile: string | undefined;
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i]!;
    const value = argv[++i];
    if (value === undefined) throw new Error(`option ${flag} needs a value`);
    if (flag === '--player') player = value;
    else if (flag === '--models-dir') modelsDir = value;
    else if (flag === '--report') reportFile = value;
    else throw new Error(`unknown option ${flag}`);
  }
  if (player !== 'rl-bot' && player !== 'evo-bot') throw new Error('--player must be rl-bot or evo-bot');
  const file = reportFile ?? join(process.cwd(), 'reports', `${player}.json`);
  const report = existsSync(file) ? parseReport(readFileSync(file, 'utf8')) : null;
  const manifest = await finalizeManifest(join(modelsDir, player), report);
  console.log(
    `${player}: experimental = ${manifest.experimental}${report ? '' : ' (no evaluation report found)'}`,
  );
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main(process.argv.slice(2)).catch((e: unknown) => {
    console.error(`finalize: ${(e as Error).message}`);
    process.exit(1);
  });
}
