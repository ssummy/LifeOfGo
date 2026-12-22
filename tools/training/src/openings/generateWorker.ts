/** Worker thread body of the Opening_Generator: generates a range of slots per message. */
import { parentPort, workerData } from 'node:worker_threads';
import { generateSlot } from './generate';
import type { GenWorkerReply, GenWorkerRequest, GeneratorConfig } from './generate';

const port = parentPort;
if (port) {
  const cfg = workerData as GeneratorConfig;
  port.on('message', (m: GenWorkerRequest) => {
    try {
      const positions = [];
      for (let k = m.first; k < m.first + m.count; k++) positions.push(generateSlot(cfg, k));
      port.postMessage({ ok: true, first: m.first, positions } satisfies GenWorkerReply);
    } catch (e) {
      port.postMessage({ ok: false, first: m.first, error: (e as Error).message } satisfies GenWorkerReply);
    }
  });
}
