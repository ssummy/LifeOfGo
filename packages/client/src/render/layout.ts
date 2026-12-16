import type { GameState, Point, Team } from '@go-life/engine';

export interface Layout {
  /** Distance between neighboring grid lines, in CSS pixels. */
  cell: number;
  originX: number;
  originY: number;
  statusTop: number;
  statusHeight: number;
}

export const STATUS_HEIGHT = 28;

export function computeLayout(width: number, height: number, size: number): Layout {
  const statusHeight = STATUS_HEIGHT;
  const boardArea = Math.min(width, height - statusHeight);
  const cell = Math.max(1, boardArea / size);
  const originX = (width - cell * size) / 2 + cell / 2;
  const originY = cell / 2;
  return { cell, originX, originY, statusTop: height - statusHeight, statusHeight };
}

/** Maps a pixel position to the nearest board point, or null when outside the grid. */
export function pixelToPoint(layout: Layout, size: number, x: number, y: number): Point | null {
  const gx = Math.floor((x - (layout.originX - layout.cell / 2)) / layout.cell);
  const gy = Math.floor((y - (layout.originY - layout.cell / 2)) / layout.cell);
  if (gx < 0 || gy < 0 || gx >= size || gy >= size) return null;
  return gy * size + gx;
}

export function pointToPixel(layout: Layout, size: number, point: Point): { x: number; y: number } {
  return {
    x: layout.originX + (point % size) * layout.cell,
    y: layout.originY + Math.floor(point / size) * layout.cell,
  };
}

/** Shape used for each team, so color is not the only cue (Requirement 9.8). */
export const TEAM_SHAPE: Record<Team, 'filled-circle' | 'ring-with-dot'> = {
  black: 'filled-circle',
  white: 'ring-with-dot',
};

export interface StatusInfo {
  turn: number;
  toMove: Team;
  black: number;
  white: number;
  komi: number;
  lifeActive: boolean;
}

export function statusInfo(state: GameState): StatusInfo {
  let black = 0;
  let white = 0;
  for (const c of state.board) {
    if (c === 1) black++;
    else if (c === 2) white++;
  }
  return {
    turn: state.turnNumber,
    toMove: state.toMove,
    black,
    white,
    komi: state.config.komi,
    lifeActive: state.turnNumber >= state.config.lifeActivationTurn,
  };
}

export function statusText(info: StatusInfo): string {
  const mover = info.toMove === 'black' ? 'Black' : 'White';
  return (
    `Turn ${info.turn} | ${mover} to move | ` +
    `Black ${info.black} | White ${info.white} | ` +
    `Komi ${info.komi} | Life ${info.lifeActive ? 'active' : 'inactive'}`
  );
}
