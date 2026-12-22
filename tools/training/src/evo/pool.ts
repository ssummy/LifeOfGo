/**
 * `worker_threads` pool for fitness games. Results are returned in schedule order, and every game
 * is a pure function of its spec and the weights, so output does not depend on the worker count
 * (Requirement 7.9).
 */
import { Worker } from 'node:worker_threads';
import type { EvoGameConfig, EvoGameResult } from './fitness';
import type { GameSpec } from './schedule';
import type { EvoWorkerInit, EvoWorkerReply, EvoWorkerRequest } from './poolWorker';

export interface EvoPool {
  /** Plays every spec against `population` and returns results in spec order. */
  play(specs: readonly GameSpec[], population: readonly Float32Array[]): Promise<EvoGameResult[]>;
  close(): Promise<void>;
}

/** Starts `workers` worker threads (at least 1). Call `close()` when done. */
export function createEvoPool(workers: number, cfg: EvoGameConfig): EvoPool {
  if (!Number.isInteger(workers) || workers < 1) throw new Error('workers must be a positive integer');
  const init: EvoWorkerInit = cfg;
  const threads: Worker[] = [];
  for (let i = 0; i < workers; i++) {
    threads.push(
      new Worker(new URL('./poolWorker.ts', import.meta.url), { workerData: init, execArgv: ['--import', 'tsx'] }),
    );
  }

  const play = (specs: readonly GameSpec[], population: readonly Float32Array[]): Promise<EvoGameResult[]> => {
    if (specs.length === 0) return Promise.resolve([]);
    const results = new Array<EvoGameResult>(specs.length);
    let next = 0;
    let done = 0;
    return new Promise<EvoGameResult[]>((resolve, reject) => {
      let settled = false;
      const listeners: Array<() => void> = [];
      const finish = (err?: Error): void => {
        if (settled) return;
        settled = true;
        for (const off of listeners) off();
        if (err) reject(err);
        else resolve(results);
      };
      const side = (id: number | 'bob'): Float32Array | 'bob' => (id === 'bob' ? 'bob' : population[id]!);
      const dispatch = (w: Worker): void => {
        if (next >= specs.length) return;
        const s = specs[next]!;
        w.postMessage({ slot: next, seed: s.seed, black: side(s.blackId), white: side(s.whiteId) } satisfies EvoWorkerRequest);
        next++;
      };
      for (const w of threads) {
        const onMessage = (m: EvoWorkerReply): void => {
          if (!m.ok) return finish(new Error(`evolution game ${m.slot} failed: ${m.error}`));
          results[m.slot] = m.result;
          if (++done === specs.length) return finish();
          dispatch(w);
        };
        const onError = (e: Error): void => finish(e);
        w.on('message', onMessage);
        w.on('error', onError);
        listeners.push(() => {
          w.off('message', onMessage);
          w.off('error', onError);
        });
        dispatch(w);
      }
    });
  };

  return {
    play,
    close: async () => {
      await Promise.all(threads.map((w) => w.terminate()));
    },
  };
}
