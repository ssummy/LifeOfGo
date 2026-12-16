import { z } from 'zod';

/** Maximum size in bytes of an inbound client message (12.15). */
export const MAX_MESSAGE_BYTES = 4096;
/** Generous cap for server-to-client messages, which carry full state. */
export const MAX_SERVER_MESSAGE_BYTES = 1_048_576;

const codeSchema = z.string().regex(/^[A-Za-z0-9]{6}$/);
const tokenSchema = z.string().min(1).max(128);
const teamSchema = z.enum(['black', 'white']);

export const configSchema = z
  .object({
    size: z.union([z.literal(9), z.literal(13), z.literal(19)]),
    komi: z.number().finite(),
    lifeActivationTurn: z.number().int().min(1).max(50),
    borderRuleGraceTurns: z.number().int().min(0).max(100),
    repetitionRule: z.enum(['positional-superko', 'border']),
  })
  .strict();

export const actionSchema = z.discriminatedUnion('type', [
  z.object({ type: z.literal('place'), point: z.number().int().min(0).max(360) }).strict(),
  z.object({ type: z.literal('pass') }).strict(),
  z.object({ type: z.literal('resign') }).strict(),
]);

/** Wire form of GameState: the serializer shape (config plus move list). */
export const wireStateSchema = z
  .object({
    version: z.literal(1),
    config: configSchema,
    moves: z.array(actionSchema),
    resigned: teamSchema.nullable(),
  })
  .passthrough();

const pointList = z.array(z.number().int().min(0).max(360));
const boardArray = z.array(z.number().int().min(0).max(2)).max(361);

export const wireTraceSchema = z.object({
  afterStep2: boardArray,
  afterStep4: boardArray,
  removedByGo: pointList,
  died: pointList,
  born: pointList,
  removedByGoAfterLife: pointList,
});

// Client to server
export const clientMessageSchema = z.discriminatedUnion('type', [
  z.object({ type: z.literal('create'), config: configSchema.partial().optional() }).strict(),
  z.object({ type: z.literal('join'), code: codeSchema }).strict(),
  z.object({ type: z.literal('reconnect'), code: codeSchema, token: tokenSchema }).strict(),
  z.object({ type: z.literal('action'), action: actionSchema }).strict(),
]);

// Server to client
export const serverMessageSchema = z.discriminatedUnion('type', [
  z.object({ type: z.literal('created'), code: codeSchema, token: tokenSchema, team: teamSchema }),
  z.object({ type: z.literal('joined'), code: codeSchema, token: tokenSchema, team: teamSchema }),
  z.object({ type: z.literal('start'), config: configSchema, state: wireStateSchema }),
  z.object({
    type: z.literal('update'),
    action: actionSchema,
    state: wireStateSchema,
    trace: wireTraceSchema,
  }),
  z.object({ type: z.literal('rejected'), reason: z.string().max(100) }),
  z.object({ type: z.literal('error'), code: z.string().max(100), message: z.string().max(500) }),
  z.object({ type: z.literal('opponent-disconnected') }),
  z.object({ type: z.literal('opponent-reconnected') }),
  z.object({
    type: z.literal('ended'),
    winner: z.union([teamSchema, z.literal('draw')]),
    reason: z.enum(['passes', 'resign', 'disconnect']),
  }),
]);

export type WireConfig = z.infer<typeof configSchema>;
export type ClientMessage = z.infer<typeof clientMessageSchema>;
export type ServerMessage = z.infer<typeof serverMessageSchema>;

export type ValidationResult<T> =
  | { ok: true; message: T }
  | { ok: false; error: 'too-large' | 'invalid-json' | 'invalid-message' };

function byteLength(raw: string | Uint8Array): number {
  return typeof raw === 'string' ? new TextEncoder().encode(raw).length : raw.byteLength;
}

function validate<T>(
  schema: z.ZodType<T>,
  raw: unknown,
  maxBytes: number,
): ValidationResult<T> {
  let value = raw;
  if (typeof raw === 'string' || raw instanceof Uint8Array) {
    if (byteLength(raw) > maxBytes) return { ok: false, error: 'too-large' };
    try {
      value = JSON.parse(typeof raw === 'string' ? raw : new TextDecoder().decode(raw));
    } catch {
      return { ok: false, error: 'invalid-json' };
    }
  } else {
    let size: number;
    try {
      size = new TextEncoder().encode(JSON.stringify(raw) ?? '').length;
    } catch {
      return { ok: false, error: 'invalid-message' };
    }
    if (size > maxBytes) return { ok: false, error: 'too-large' };
  }
  const parsed = schema.safeParse(value);
  return parsed.success ? { ok: true, message: parsed.data } : { ok: false, error: 'invalid-message' };
}

/** Validates an inbound client payload (raw text/bytes or parsed value): 4 KB cap plus schema. Never throws. */
export function validateClientMessage(raw: unknown): ValidationResult<ClientMessage> {
  return validate(clientMessageSchema, raw, MAX_MESSAGE_BYTES);
}

/** Validates a server payload received by the client. Never throws. */
export function validateServerMessage(raw: unknown): ValidationResult<ServerMessage> {
  return validate(serverMessageSchema, raw, MAX_SERVER_MESSAGE_BYTES);
}
