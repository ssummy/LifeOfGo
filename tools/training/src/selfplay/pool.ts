/**
 * `worker_threads` pool for Node reference self-play (the "worker processes" of the requirements).
 *
 * Every game is seeded from `deriveSeed(masterSeed, iteration, gameIndex)` and results are returned in game
 * index order, so the output does not depend on the worker count (Requirements 6.13, 20.9).
 */
import { Worker } from 'node:worker_threads';
import type { PlayedGame, SelfPlayConfig } from './game';
import type { WorkerInit, WorkerReply, WorkerRequest } from './poolWorker';

export interface PoolRequest {
  /** Directory holding `manifest.json` and `weights.bin` of the RL Bot network. */
  netDir: string;
  masterSeed: number;
  iteration: number;
  /** Index of the first game of the chunk. */
  firstGame: number;
  /** Number of games in the chunk. */
  games: number;
  /** Worker threads, at least 1. */
  workers: number;
  config: Omit<SelfPlayConfig, 'manifest'>;
}

/** Plays `games` games, starting at `firstGame`, and returns them ordered by game index. */
export async function runSelfPlayChunk(req: PoolRequest): Promise<PlayedGame[]> {
  if (!Number.isInteger(req.games) || req.games < 0) throw new Error('games must be a non-negative integer');
  if (!Number.isInteger(req.workers) || req.workers < 1) throw new Error('workers must be a positive integer');
  if (req.games === 0) return [];

  const count = Math.min(req.workers, req.games);
  const init: WorkerInit = {
    netDir: req.netDir,
    masterSeed: req.masterSeed,
    iteration: req.iteration,
    config: req.config,
  };
  const results = new Array<PlayedGame>(req.games);
  let next = 0;
  let done = 0;

  return new Promise<PlayedGame[]>((resolve, reject) => {
    const workers: Worker[] = [];
    let settled = false;
    const finish = (err?: Error): void => {
      if (settled) return;
      settled = true;
      void Promise.all(workers.map((w) => w.terminate())).then(() => (err ? reject(err) : resolve(results)));
    };
    const dispatch = (w: Worker): void => {
      if (next < req.games) w.postMessage({ gameIndex: req.firstGame + next++ } satisfies WorkerRequest);
    };
    for (let i = 0; i < count; i++) {
      const w = new Worker(new URL('./poolWorker.ts', import.meta.url), {
        workerData: init,
        execArgv: ['--import', 'tsx'],
      });
      workers.push(w);
      w.on('message', (m: WorkerReply) => {
        if (!m.ok) return finish(new Error(`self-play game ${m.gameIndex} failed: ${m.error}`));
        results[m.gameIndex - req.firstGame] = m.game;
        if (++done === req.games) return finish();
        dispatch(w);
      });
      w.on('error', (e) => finish(e));
      w.on('exit', (code) => {
        if (!settled && code !== 0) finish(new Error(`self-play worker exited with code ${code}`));
      });
      dispatch(w);
    }
  });
}
