import { handleAIRequest } from './search';
import type { AIRequest, AIResponse } from './search';

// Web Worker entry: receives an AIRequest, replies with an AIResponse.
const scope = self as unknown as {
  onmessage: ((e: MessageEvent<AIRequest>) => void) | null;
  postMessage(msg: AIResponse): void;
};

scope.onmessage = (e: MessageEvent<AIRequest>) => {
  scope.postMessage(handleAIRequest(e.data));
};
