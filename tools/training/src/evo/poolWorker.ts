/**
 * Worker thread body for the evolution pool. Plays one scheduled game per message.
 */
import { parentPort, workerData } from 'node:worker_threads';
import { playEvoGame } from './fitness';
import type { EvoGameConfig, EvoGameResult } from './fitness';

export type EvoWorkerInit = EvoGameConfig;

export interface EvoWorkerRequest {
  /** Position in the batch, echoed in the reply. */
  slot: number;
  seed: number;
  black: Float32Array | 'bob';
  white: Float32Array | 'bob';
}

export type EvoWorkerReply =
  | { slot: number; ok: true; result: EvoGameResult }
  | { slot: number; ok: false; error: string };

const port = parentPort;
if (port) {
  const cfg = workerData as EvoWorkerInit;
  port.on('message', (m: EvoWorkerRequest) => {
    try {
      const result = playEvoGame({ seed: m.seed }, m.black, m.white, cfg);
      port.postMessage({ slot: m.slot, ok: true, result } satisfies EvoWorkerReply);
    } catch (e) {
      port.postMessage({ slot: m.slot, ok: false, error: (e as Error).message } satisfies EvoWorkerReply);
    }
  });
}
