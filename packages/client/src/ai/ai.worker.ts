import { handleAIRequestAsync } from './search';
import type { AIRequest, AIResponse } from './search';
import { createSerialRunner } from './serialRunner';

// Web Worker entry: receives an AIRequest, replies with an AIResponse.
// Replies are posted one per request, in request order.
const scope = self as unknown as {
  onmessage: ((e: MessageEvent<AIRequest>) => void) | null;
  postMessage(msg: AIResponse): void;
};

const run = createSerialRunner(
  (req) => handleAIRequestAsync(req),
  (res) => scope.postMessage(res),
);

scope.onmessage = (e: MessageEvent<AIRequest>) => {
  void run(e.data);
};
