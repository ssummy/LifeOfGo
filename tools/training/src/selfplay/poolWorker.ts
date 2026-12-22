/**
 * Worker thread body for the self-play pool. Loads the network once, then plays one game per message.
 */
import { parentPort, workerData } from 'node:worker_threads';
import { SIZE_CAP_BYTES, buildPolicyValueModel, fsSource, loadArtifact } from '@go-life/learned';
import type { PlayedGame, SelfPlayConfig } from './game';
import { playGame } from './game';

export interface WorkerInit {
  netDir: string;
  masterSeed: number;
  iteration: number;
  config: Omit<SelfPlayConfig, 'manifest'>;
}

export type WorkerRequest = { gameIndex: number };
export type WorkerReply =
  | { gameIndex: number; ok: true; game: PlayedGame }
  | { gameIndex: number; ok: false; error: string };

/** Loads the RL Bot artifact in `netDir` through the shared loader. Throws with the failure reason. */
export async function loadRlNet(netDir: string) {
  const res = await loadArtifact(fsSource(netDir), {
    player: 'rl-bot',
    kind: 'policy-value',
    sizeCapBytes: SIZE_CAP_BYTES['rl-bot'],
  });
  if (!res.ok) throw new Error(`cannot load net from ${netDir}: ${res.reason} (${res.detail})`);
  if (res.model.manifest.kind !== 'policy-value') throw new Error('net is not a policy-value model');
  return { manifest: res.model.manifest, model: buildPolicyValueModel(res.model.manifest, res.model.weights) };
}

async function main(): Promise<void> {
  const port = parentPort;
  if (!port) return;
  const init = workerData as WorkerInit;
  let loaded: Awaited<ReturnType<typeof loadRlNet>>;
  try {
    loaded = await loadRlNet(init.netDir);
  } catch (e) {
    port.on('message', (m: WorkerRequest) => {
      port.postMessage({ gameIndex: m.gameIndex, ok: false, error: (e as Error).message } satisfies WorkerReply);
    });
    return;
  }
  const cfg: SelfPlayConfig = { ...init.config, manifest: loaded.manifest };
  port.on('message', (m: WorkerRequest) => {
    try {
      const game = playGame(init.masterSeed, init.iteration, m.gameIndex, loaded.model, cfg);
      port.postMessage({ gameIndex: m.gameIndex, ok: true, game } satisfies WorkerReply);
    } catch (e) {
      port.postMessage({ gameIndex: m.gameIndex, ok: false, error: (e as Error).message } satisfies WorkerReply);
    }
  });
}

void main();
