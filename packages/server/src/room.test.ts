import { describe, expect, it } from 'vitest';
import { legalMoves, newGame, type GameState } from '@go-life/engine';
import { Room } from './room';

function startedRoom(config = {}) {
  const room = new Room('ABC234', config);
  const a = room.join();
  const b = room.join();
  if (!a.ok || !b.ok) throw new Error('join failed');
  return { room, black: a.token, white: b.token };
}

describe('Room', () => {
  it('seats black then white, starts on second join, rejects a third', () => {
    const room = new Room('ABC234', { size: 9, komi: 5.5, lifeActivationTurn: 3 });
    const a = room.join();
    expect(a).toMatchObject({ ok: true, team: 'black', started: false });
    expect(room.state).toBeNull();
    const b = room.join();
    expect(b).toMatchObject({ ok: true, team: 'white', started: true });
    expect(room.state?.config).toEqual(room.config);
    expect(room.config).toMatchObject({ size: 9, komi: 5.5, lifeActivationTurn: 3 });
    expect(room.join()).toEqual({ ok: false, reason: 'full' });
  });

  it('issues distinct 128-bit hex tokens', () => {
    const { black, white } = startedRoom();
    expect(black).toMatch(/^[0-9a-f]{32}$/);
    expect(white).toMatch(/^[0-9a-f]{32}$/);
    expect(black).not.toBe(white);
  });

  it('throws on an invalid creator config', () => {
    expect(() => new Room('ABC234', { lifeActivationTurn: 99 })).toThrow(RangeError);
  });

  it('accepts an in-turn legal placement and advances the state', () => {
    const { room, black } = startedRoom({ size: 9 });
    const res = room.submit(black, { type: 'place', point: 40 });
    expect(res.ok).toBe(true);
    expect(room.state?.toMove).toBe('white');
    expect(room.state?.board[40]).toBe(1);
  });

  it('rejects out-of-turn, unknown token, occupied and pre-start actions without changing state', () => {
    const room = new Room('ABC234', { size: 9 });
    const first = room.join();
    if (!first.ok) throw new Error();
    expect(room.submit(first.token, { type: 'pass' })).toEqual({ ok: false, reason: 'not-started' });
    const second = room.join();
    if (!second.ok) throw new Error();
    const before = room.state;

    expect(room.submit(second.token, { type: 'place', point: 0 })).toEqual({
      ok: false,
      reason: 'not-your-turn',
    });
    expect(room.submit('nope', { type: 'pass' })).toEqual({ ok: false, reason: 'unknown-token' });
    expect(room.state).toBe(before);

    room.submit(first.token, { type: 'place', point: 40 });
    const after = room.state;
    expect(room.submit(second.token, { type: 'place', point: 40 })).toEqual({
      ok: false,
      reason: 'occupied',
    });
    expect(room.state).toBe(after);
  });

  it('rejects actions after the game has ended', () => {
    const { room, black, white } = startedRoom({ size: 9 });
    room.submit(black, { type: 'resign' });
    expect(room.state?.status).toBe('ended');
    expect(room.submit(white, { type: 'pass' })).toEqual({ ok: false, reason: 'game-over' });
  });

  it('auto-passes for a player with no legal move and ends on two passes', () => {
    const { room, black } = startedRoom({ size: 9, lifeActivationTurn: 50 });
    // White (to move after black passes) has no legal placement: points 0, 40 and 80 are
    // empty, 0 is suicide for white (white stones 1 and 9), and 40/80 are black's eyes.
    const s: GameState = newGame({ size: 9, lifeActivationTurn: 50 });
    s.board.fill(1);
    s.board[0] = 0;
    s.board[1] = 2;
    s.board[9] = 2;
    s.board[40] = 0;
    s.board[80] = 0;
    (room as unknown as { _state: GameState })._state = s;

    const res = room.submit(black, { type: 'pass' });
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    expect(res.steps.map((x) => [x.team, x.action.type, x.auto])).toEqual([
      ['black', 'pass', false],
      ['white', 'pass', true],
    ]);
    expect(room.state?.status).toBe('ended');
    expect(room.state?.result?.reason).toBe('passes');
  });

  it('does not auto-pass when the next player has a legal move', () => {
    const { room, black } = startedRoom({ size: 9 });
    const res = room.submit(black, { type: 'place', point: 0 });
    expect(res.ok && res.steps.length).toBe(1);
    expect(legalMoves(room.state!).length).toBeGreaterThan(0);
  });
});
