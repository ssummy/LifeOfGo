/**
 * `worker_threads` pool for Arena games (the "worker processes" of Requirement 15.6).
 *
 * Results come back in task order. A game that fails is retried once with the same seed on any
 * worker; a second failure rejects the whole batch. Every game seed is
 * `deriveSeed(seed, matchupId, gameIndex)` and the learned player is Black in even games.
 */
import { Worker } from 'node:worker_threads';
import { deriveSeed } from '@go-life/learned';
import type { AgentOptions } from './agents';
import { outcomeFor } from './match';
import type { MatchConfig, MatchResult } from './match';
import type { ArenaWorkerInit, ArenaWorkerReply, ArenaWorkerRequest } from './poolWorker';
import { learnedColor, matchStats } from './stats';
import type { MatchStats } from './stats';

export interface GameTask {
  seed: number;
  /** Agent specs, see `parseAgentSpec`. */
  black: string;
  white: string;
}

export interface ArenaPool {
  /** Plays every task and returns results in task order. */
  play(tasks: readonly GameTask[], onGame?: (done: number, total: number) => void): Promise<MatchResult[]>;
  close(): Promise<void>;
}

/** Starts `workers` worker threads (at least 1). Call `close()` when done. */
export function createArenaPool(workers: number, match: MatchConfig, agents: AgentOptions = {}): ArenaPool {
  if (!Number.isInteger(workers) || workers < 1) throw new Error('workers must be a positive integer');
  const init: ArenaWorkerInit = { match, agents };
  const threads: Worker[] = [];
  for (let i = 0; i < workers; i++) {
    threads.push(
      new Worker(new URL('./poolWorker.ts', import.meta.url), { workerData: init, execArgv: ['--import', 'tsx'] }),
    );
  }
  const play = (tasks: readonly GameTask[], onGame?: (done: number, total: number) => void): Promise<MatchResult[]> => {
    if (tasks.length === 0) return Promise.resolve([]);
    const results = new Array<MatchResult>(tasks.length);
    /** Slots waiting for a worker; failed slots are pushed back once. */
    const queue: number[] = tasks.map((_, i) => i);
    const retried = new Set<number>();
    let done = 0;
    return new Promise<MatchResult[]>((resolve, reject) => {
      let settled = false;
      const listeners: Array<() => void> = [];
      const finish = (err?: Error): void => {
        if (settled) return;
        settled = true;
        for (const off of listeners) off();
        if (err) reject(err);
        else resolve(results);
      };
      const dispatch = (w: Worker): void => {
        const slot = queue.shift();
        if (slot === undefined) return;
        const t = tasks[slot]!;
        w.postMessage({ slot, seed: t.seed, black: t.black, white: t.white } satisfies ArenaWorkerRequest);
      };
      const idle = new Set<Worker>();
      const pump = (): void => {
        for (const w of [...idle]) {
          if (queue.length === 0) return;
          idle.delete(w);
          dispatch(w);
        }
      };
      for (const w of threads) {
        const onMessage = (m: ArenaWorkerReply): void => {
          if (settled) return;
          if (!m.ok) {
            if (retried.has(m.slot)) return finish(new Error(`arena game ${m.slot} failed twice: ${m.error}`));
            retried.add(m.slot);
            queue.push(m.slot);
          } else {
            results[m.slot] = m.result;
            done++;
            onGame?.(done, tasks.length);
            if (done === tasks.length) return finish();
          }
          idle.add(w);
          pump();
        };
        const onError = (e: Error): void => finish(e);
        w.on('message', onMessage);
        w.on('error', onError);
        listeners.push(() => {
          w.off('message', onMessage);
          w.off('error', onError);
        });
        idle.add(w);
      }
      pump();
    });
  };
  return {
    play,
    close: async () => {
      await Promise.all(threads.map((w) => w.terminate()));
    },
  };
}

export interface MatchupSpec {
  /** Numeric id mixed into the game seeds. */
  id: number;
  /** Agent spec of the learned player (the player the statistics describe). */
  learned: string;
  opponent: string;
  games: number;
  seed: number;
}

export interface MatchupResult {
  spec: MatchupSpec;
  stats: MatchStats;
  /** Plies per game, in game order. */
  plies: number[];
  /** Games that stopped at `maxTurns`. */
  truncated: number;
  wallClockSeconds: number;
}

/** Game tasks of a matchup. The learned player is Black when the game index is even. */
export function matchupTasks(spec: MatchupSpec): GameTask[] {
  return Array.from({ length: spec.games }, (_, i) => {
    const learnedBlack = learnedColor(i) === 'black';
    return {
      seed: deriveSeed(spec.seed, spec.id, i),
      black: learnedBlack ? spec.learned : spec.opponent,
      white: learnedBlack ? spec.opponent : spec.learned,
    };
  });
}

/** Plays a matchup on the pool and tallies it from the learned player's point of view. */
export async function runMatchup(
  pool: ArenaPool,
  spec: MatchupSpec,
  onGame?: (done: number, total: number) => void,
  clock: () => number = Date.now,
): Promise<MatchupResult> {
  const started = clock();
  const results = await pool.play(matchupTasks(spec), onGame);
  const counts = { wins: 0, losses: 0, draws: 0 };
  results.forEach((r, i) => {
    const o = outcomeFor(r.winner, learnedColor(i));
    if (o === 'win') counts.wins++;
    else if (o === 'loss') counts.losses++;
    else counts.draws++;
  });
  return {
    spec,
    stats: matchStats(counts),
    plies: results.map((r) => r.plies),
    truncated: results.filter((r) => r.truncated).length,
    wallClockSeconds: (clock() - started) / 1000,
  };
}
