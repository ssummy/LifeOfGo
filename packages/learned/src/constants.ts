/** Default per-move latency budget on 19x19, in milliseconds. */
export const LATENCY_BUDGET_MS = 100;

/** Highest latency budget a report may record, in milliseconds. */
export const MAX_LATENCY_BUDGET_MS = 300;

/** Maximum total artifact size (manifest.json + weights.bin) per learned player. */
export const SIZE_CAP_BYTES = {
  'rl-bot': 1024 * 1024,
  'evo-bot': 16 * 1024,
} as const;

/** Limits on the RL network architecture. */
export const ARCH_LIMITS = {
  maxResidualBlocks: 4,
  maxChannels: 32,
} as const;

/** Seed tag ("OPEN") of the opening choice stream; keeps it apart from move sampling streams. */
export const OPENING_TAG = 0x4f50454e;

/** Terminal scores, same values as Do Better Bob. */
export const WIN_SCORE = 1_000_000_000;
export const LOSS_SCORE = -1_000_000_000;
export const DRAW_SCORE = 0;
