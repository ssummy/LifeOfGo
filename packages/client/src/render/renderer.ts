import { lifeGeneration, type GameState, type Point, type TurnTrace } from '@go-life/engine';
import {
  createBrowserClock,
  TracePlayer,
  wipePolygon,
  type Clock,
  type Frame,
} from './animation';
import {
  computeLayout,
  pixelToPoint,
  pointToPixel,
  statusInfo,
  statusText,
  type Layout,
} from './layout';
import { previewLife, previewTurn } from './preview';

export interface RendererHandlers {
  /** Hover moved to a point, or left the grid. */
  onHover?(point: Point | null): void;
  /** The user selected a point (mouse click or touch tap). */
  onSelect?(point: Point): void;
}

export interface RendererOptions {
  clock?: Clock;
  handlers?: RendererHandlers;
  reducedMotion?: boolean;
  showPreview?: boolean;
}

/** Canvas renderer for the board, stones, preview overlay, and status bar. */
export class Renderer {
  private readonly ctx: CanvasRenderingContext2D;
  private readonly player: TracePlayer;
  private handlers: RendererHandlers;
  private state: GameState | null = null;
  private frame: Frame | null = null;
  private hover: Point | null = null;
  private downPoint: Point | null = null;
  private lastMove: Point | null = null;
  private reducedMotion: boolean;
  private showPreview: boolean;
  private layout: Layout = computeLayout(1, 1, 1);

  constructor(private readonly canvas: HTMLCanvasElement, options: RendererOptions = {}) {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D context is not available');
    this.ctx = ctx;
    this.player = new TracePlayer(options.clock ?? createBrowserClock());
    this.handlers = options.handlers ?? {};
    this.reducedMotion =
      options.reducedMotion ??
      (typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches);
    this.showPreview = options.showPreview ?? false;
    canvas.style.touchAction = 'none';
    canvas.addEventListener('pointermove', this.onPointerMove);
    canvas.addEventListener('pointerdown', this.onPointerDown);
    canvas.addEventListener('pointerup', this.onPointerUp);
    canvas.addEventListener('pointerleave', this.onPointerLeave);
    canvas.addEventListener('pointercancel', this.onPointerLeave);
  }

  destroy(): void {
    this.player.stop();
    this.canvas.removeEventListener('pointermove', this.onPointerMove);
    this.canvas.removeEventListener('pointerdown', this.onPointerDown);
    this.canvas.removeEventListener('pointerup', this.onPointerUp);
    this.canvas.removeEventListener('pointerleave', this.onPointerLeave);
    this.canvas.removeEventListener('pointercancel', this.onPointerLeave);
  }

  setHandlers(handlers: RendererHandlers): void {
    this.handlers = handlers;
  }

  setReducedMotion(value: boolean): void {
    this.reducedMotion = value;
  }

  setShowPreview(value: boolean): void {
    this.showPreview = value;
    this.draw();
  }

  /** Highlights the last placement point with a ring; `null` clears it. */
  setLastMove(point: Point | null): void {
    this.lastMove = point;
    this.draw();
  }

  /** Shows a state immediately, cancelling any running animation. */
  setState(state: GameState): void {
    this.player.stop();
    this.state = state;
    this.frame = null;
    this.draw();
  }

  /**
   * Shows `next` after animating the turn described by `trace`. `before` is the
   * state prior to the turn.
   */
  playTrace(before: GameState, next: GameState, trace: TurnTrace, onDone?: () => void): void {
    this.state = next;
    this.player.play(
      before.board,
      trace,
      { reducedMotion: this.reducedMotion },
      (frame) => {
        this.frame = frame.done ? null : frame;
        this.draw();
      },
      onDone,
    );
  }

  /** Resizes the backing store to the canvas CSS size and redraws. */
  resize(): void {
    const dpr = typeof devicePixelRatio === 'number' ? devicePixelRatio : 1;
    const w = this.canvas.clientWidth || this.canvas.width;
    const h = this.canvas.clientHeight || this.canvas.height;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw();
  }

  // ---- input -------------------------------------------------------------

  private eventPoint(e: PointerEvent): Point | null {
    if (!this.state) return null;
    const rect = this.canvas.getBoundingClientRect();
    return pixelToPoint(this.layout, this.state.config.size, e.clientX - rect.left, e.clientY - rect.top);
  }

  private setHover(point: Point | null): void {
    if (point === this.hover) return;
    this.hover = point;
    this.handlers.onHover?.(point);
    this.draw();
  }

  private readonly onPointerMove = (e: PointerEvent): void => {
    this.setHover(this.eventPoint(e));
  };

  private readonly onPointerDown = (e: PointerEvent): void => {
    const p = this.eventPoint(e);
    this.downPoint = p;
    this.setHover(p);
  };

  private readonly onPointerUp = (e: PointerEvent): void => {
    const p = this.eventPoint(e);
    const down = this.downPoint;
    this.downPoint = null;
    if (p !== null && p === down) this.handlers.onSelect?.(p);
    if (e.pointerType === 'touch') this.setHover(null);
  };

  private readonly onPointerLeave = (): void => {
    this.downPoint = null;
    this.setHover(null);
  };

  // ---- drawing -----------------------------------------------------------

  draw(): void {
    const ctx = this.ctx;
    const dpr = typeof devicePixelRatio === 'number' ? devicePixelRatio : 1;
    const width = this.canvas.width / dpr;
    const height = this.canvas.height / dpr;
    ctx.clearRect(0, 0, width, height);
    if (!this.state) return;
    const state = this.state;
    const size = state.config.size;
    this.layout = computeLayout(width, height, size);
    const layout = this.layout;

    ctx.fillStyle = '#e8c27a';
    ctx.fillRect(0, 0, width, layout.statusTop);
    this.drawGrid(size);

    const board = this.frame ? this.frame.board : state.board;
    if (this.hover !== null && board[this.hover] === 0 && state.status === 'playing') {
      const { x, y } = pointToPixel(layout, size, this.hover);
      ctx.fillStyle = state.toMove === 'black' ? 'rgba(0,0,0,0.3)' : 'rgba(255,255,255,0.6)';
      ctx.beginPath();
      ctx.arc(x, y, layout.cell * 0.4, 0, Math.PI * 2);
      ctx.fill();
    }

    for (let p = 0; p < board.length; p++) {
      const c = board[p];
      if (c === 1 || c === 2) this.drawStone(p, c, size);
    }
    if (this.frame) {
      for (const s of this.frame.erasing) this.drawStone(s.point, s.cell, size, s.progress);
    } else if (this.showPreview) {
      this.drawPreview(board, size);
    }
    if (this.lastMove !== null && this.lastMove >= 0 && this.lastMove < board.length) {
      const { x, y } = pointToPixel(layout, size, this.lastMove);
      ctx.strokeStyle = '#d02020';
      ctx.lineWidth = Math.max(2, layout.cell * 0.08);
      ctx.beginPath();
      ctx.arc(x, y, layout.cell * 0.5, 0, Math.PI * 2);
      ctx.stroke();
    }
    this.drawStatus(width);
  }

  private drawGrid(size: number): void {
    const { ctx, layout } = this;
    ctx.strokeStyle = '#5a4020';
    ctx.lineWidth = 1;
    ctx.beginPath();
    const last = (size - 1) * layout.cell;
    for (let i = 0; i < size; i++) {
      const o = i * layout.cell;
      ctx.moveTo(layout.originX + o, layout.originY);
      ctx.lineTo(layout.originX + o, layout.originY + last);
      ctx.moveTo(layout.originX, layout.originY + o);
      ctx.lineTo(layout.originX + last, layout.originY + o);
    }
    ctx.stroke();
  }

  private drawStone(point: Point, cell: 1 | 2, size: number, wipeProgress = 0): void {
    const { ctx, layout } = this;
    const { x, y } = pointToPixel(layout, size, point);
    const r = layout.cell * 0.42;
    ctx.save();
    if (wipeProgress > 0) {
      const poly = wipePolygon(wipeProgress);
      if (!poly) {
        ctx.restore();
        return;
      }
      const left = x - layout.cell / 2;
      const top = y - layout.cell / 2;
      ctx.beginPath();
      poly.forEach(([u, v], i) => {
        const px = left + u * layout.cell;
        const py = top + v * layout.cell;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.clip();
    }
    this.paintStone(x, y, r, cell, 1);
    ctx.restore();
  }

  /** Black: filled circle. White: light disc with a dark ring and inner dot. */
  private paintStone(x: number, y: number, r: number, cell: 1 | 2, alpha: number): void {
    const ctx = this.ctx;
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    if (cell === 1) {
      ctx.fillStyle = '#111';
      ctx.fill();
    } else {
      ctx.fillStyle = '#fafafa';
      ctx.fill();
      ctx.strokeStyle = '#111';
      ctx.lineWidth = Math.max(1.5, r * 0.15);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x, y, r * 0.3, 0, Math.PI * 2);
      ctx.fillStyle = '#111';
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  /**
   * Preview overlay: faint stones are born and red crosses die in the next Life step, dashed
   * orange rings mark groups in atari, and purple squares mark stones the Go capture after the
   * Life step would remove.
   */
  private drawPreview(board: Uint8Array, size: number): void {
    const { ctx, layout } = this;
    const turn = this.state ? previewTurn(this.state) : { ...previewLife(board), atari: [], capturedAfterLife: [] };
    const { born, dying } = turn;
    const next = lifeGeneration(board);
    for (const p of born) {
      const c = next[p];
      if (c !== 1 && c !== 2) continue;
      const { x, y } = pointToPixel(layout, size, p);
      this.paintStone(x, y, layout.cell * 0.32, c, 0.4);
    }
    ctx.strokeStyle = '#c00';
    ctx.lineWidth = 2;
    for (const p of dying) {
      const { x, y } = pointToPixel(layout, size, p);
      const d = layout.cell * 0.25;
      ctx.beginPath();
      ctx.moveTo(x - d, y - d);
      ctx.lineTo(x + d, y + d);
      ctx.moveTo(x + d, y - d);
      ctx.lineTo(x - d, y + d);
      ctx.stroke();
    }
    ctx.save();
    ctx.strokeStyle = '#e07000';
    ctx.lineWidth = Math.max(2, layout.cell * 0.07);
    ctx.setLineDash([Math.max(3, layout.cell * 0.12), Math.max(2, layout.cell * 0.08)]);
    for (const p of turn.atari) {
      const { x, y } = pointToPixel(layout, size, p);
      ctx.beginPath();
      ctx.arc(x, y, layout.cell * 0.46, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
    ctx.strokeStyle = '#8a2be2';
    ctx.lineWidth = Math.max(2, layout.cell * 0.07);
    for (const p of turn.capturedAfterLife) {
      const { x, y } = pointToPixel(layout, size, p);
      const h = layout.cell * 0.3;
      ctx.strokeRect(x - h, y - h, h * 2, h * 2);
    }
  }

  private drawStatus(width: number): void {
    const { ctx, layout } = this;
    ctx.fillStyle = '#222';
    ctx.fillRect(0, layout.statusTop, width, layout.statusHeight);
    ctx.fillStyle = '#fff';
    ctx.font = '13px sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillText(statusText(statusInfo(this.state as GameState)), 8, layout.statusTop + layout.statusHeight / 2);
  }
}
