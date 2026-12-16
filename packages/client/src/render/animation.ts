import { lifeGeneration, type Point, type TurnTrace } from '@go-life/engine';

/** Duration of one Erase_Animation (Requirements 9.10, 9.11). */
export const ERASE_DURATION_MS = 250;

/** Injectable time source so the scheduler can be tested without real timers. */
export interface Clock {
  now(): number;
  request(cb: () => void): number;
  cancel(handle: number): void;
}

export function createBrowserClock(): Clock {
  return {
    now: () => performance.now(),
    request: (cb) => requestAnimationFrame(() => cb()),
    cancel: (h) => cancelAnimationFrame(h),
  };
}

export interface ErasingStone {
  point: Point;
  /** 1 = black, 2 = white */
  cell: 1 | 2;
}

export interface TimelineStep {
  /** Board once this step has finished, with erasing stones already gone. */
  board: Uint8Array;
  /** Stones wiped out during this step; all of them animate simultaneously. */
  erasing: ErasingStone[];
}

export interface ErasingFrameStone extends ErasingStone {
  /** 0..1 */
  progress: number;
}

export interface Frame {
  board: Uint8Array;
  erasing: ErasingFrameStone[];
  done: boolean;
}

function stonesAt(board: Uint8Array, points: Point[]): ErasingStone[] {
  const out: ErasingStone[] = [];
  for (const point of points) {
    const c = board[point];
    if (c === 1 || c === 2) out.push({ point, cell: c });
  }
  return out;
}

/**
 * Splits a turn into ordered steps (Go capture, Life, Go capture after Life).
 * Births are part of the step board, so they appear instantly. Each step's
 * removals share one animation.
 *
 * @param before board before the turn (used for colors of stones captured in step 2)
 */
export function buildTimeline(before: Uint8Array, trace: TurnTrace): TimelineStep[] {
  const afterStep2 = trace.afterStep2;
  // The placed stone is on afterStep2, so a step-2 capture's color comes from
  // the pre-turn board (captured stones were already there).
  const goErase = stonesAt(before, trace.removedByGo);

  const life =
    trace.died.length > 0 || trace.born.length > 0 ? lifeGeneration(afterStep2) : afterStep2;
  const lifeErase = stonesAt(afterStep2, trace.died);
  const afterLifeErase = stonesAt(life, trace.removedByGoAfterLife);

  return [
    { board: afterStep2, erasing: goErase },
    { board: life, erasing: lifeErase },
    { board: trace.afterStep4, erasing: afterLifeErase },
  ];
}

/** Total animated duration of a timeline. */
export function timelineDuration(steps: TimelineStep[]): number {
  return steps.filter((s) => s.erasing.length > 0).length * ERASE_DURATION_MS;
}

/** Pure frame sampler. Steps with nothing to erase take no time. */
export function frameAt(steps: TimelineStep[], elapsedMs: number): Frame {
  let start = 0;
  for (const step of steps) {
    if (step.erasing.length === 0) continue;
    if (elapsedMs < start + ERASE_DURATION_MS) {
      const progress = Math.max(0, (elapsedMs - start) / ERASE_DURATION_MS);
      return {
        board: step.board,
        erasing: step.erasing.map((s) => ({ ...s, progress })),
        done: false,
      };
    }
    start += ERASE_DURATION_MS;
  }
  const last = steps[steps.length - 1];
  return { board: last ? last.board : new Uint8Array(0), erasing: [], done: true };
}

/**
 * Corner-to-corner diagonal wipe of one cell. Returns the polygon (in unit
 * cell coordinates, origin top-left) that is still visible at `progress`,
 * or null when nothing is left.
 */
export function wipePolygon(progress: number): Array<[number, number]> | null {
  const t = Math.min(1, Math.max(0, progress)) * 2;
  if (t >= 2) return null;
  if (t <= 1) {
    return t === 0
      ? [[0, 0], [1, 0], [1, 1], [0, 1]]
      : [[t, 0], [1, 0], [1, 1], [0, 1], [0, t]];
  }
  return [[1, t - 1], [1, 1], [t - 1, 1]];
}

export interface PlayOptions {
  reducedMotion: boolean;
}

/** Drives a timeline from a Clock and reports frames. */
export class TracePlayer {
  private handle: number | null = null;
  private runId = 0;

  constructor(private readonly clock: Clock) {}

  get playing(): boolean {
    return this.handle !== null;
  }

  /**
   * Plays a turn. With reduced motion, or when nothing is removed, the final
   * board is reported at once with no animation.
   */
  play(
    before: Uint8Array,
    trace: TurnTrace,
    options: PlayOptions,
    onFrame: (frame: Frame) => void,
    onDone?: () => void,
  ): void {
    this.stop();
    const steps = buildTimeline(before, trace);
    if (options.reducedMotion || timelineDuration(steps) === 0) {
      onFrame({ board: trace.afterStep4, erasing: [], done: true });
      onDone?.();
      return;
    }
    const id = ++this.runId;
    const startedAt = this.clock.now();
    const tick = (): void => {
      if (id !== this.runId) return;
      const frame = frameAt(steps, this.clock.now() - startedAt);
      onFrame(frame);
      if (frame.done) {
        this.handle = null;
        onDone?.();
      } else {
        this.handle = this.clock.request(tick);
      }
    };
    tick();
  }

  /** Cancels any running animation without emitting a frame. */
  stop(): void {
    this.runId++;
    if (this.handle !== null) this.clock.cancel(this.handle);
    this.handle = null;
  }
}
