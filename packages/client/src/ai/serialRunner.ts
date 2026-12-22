import type { AIRequest, AIResponse } from './search';

/**
 * Serial runner for the AI worker. Handles requests one at a time and posts
 * exactly one reply per request, in request order. A throwing or rejecting
 * handler yields a `pass` reply.
 *
 * Kept free of Worker globals so tests can drive it directly.
 */
export function createSerialRunner(
  handler: (req: AIRequest) => AIResponse | Promise<AIResponse>,
  post: (res: AIResponse) => void,
): (req: AIRequest) => Promise<void> {
  let tail: Promise<void> = Promise.resolve();
  return (req) => {
    const run = async (): Promise<void> => {
      let res: AIResponse;
      try {
        res = await handler(req);
      } catch {
        res = { action: { type: 'pass' } };
      }
      post(res);
    };
    tail = tail.then(run);
    return tail;
  };
}
