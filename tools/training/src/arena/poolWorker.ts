/**
 * Worker thread body for the Arena pool. Creates each agent once (learned artifacts are loaded
 * through the shared loader), then plays one game per message.
 */
import { parentPort, workerData } from 'node:worker_threads';
import { createAgent } from './agents';
import type { Agent, AgentOptions } from './agents';
import { playMatchGame } from './match';
import type { MatchConfig, MatchResult } from './match';

export interface ArenaWorkerInit {
  match: MatchConfig;
  agents: AgentOptions;
}

export interface ArenaWorkerRequest {
  /** Position in the batch, echoed in the reply. */
  slot: number;
  seed: number;
  black: string;
  white: string;
}

export type ArenaWorkerReply =
  | { slot: number; ok: true; result: MatchResult }
  | { slot: number; ok: false; error: string };

const port = parentPort;
if (port) {
  const init = workerData as ArenaWorkerInit;
  const agents = new Map<string, Promise<Agent>>();
  const agentFor = (spec: string): Promise<Agent> => {
    let a = agents.get(spec);
    if (!a) {
      a = createAgent(spec, init.agents);
      agents.set(spec, a);
      // A failed load must not be cached, so that the pool's one retry can try again.
      a.catch(() => agents.delete(spec));
    }
    return a;
  };
  port.on('message', (m: ArenaWorkerRequest) => {
    void (async () => {
      try {
        const [black, white] = await Promise.all([agentFor(m.black), agentFor(m.white)]);
        const result = playMatchGame(black, white, m.seed, init.match);
        port.postMessage({ slot: m.slot, ok: true, result } satisfies ArenaWorkerReply);
      } catch (e) {
        port.postMessage({ slot: m.slot, ok: false, error: (e as Error).message } satisfies ArenaWorkerReply);
      }
    })();
  });
}
