import { DEFAULT_CONFIG } from '@go-life/engine';
import { describe, expect, it } from 'vitest';
import { CASE_SIZES, buildCaseSpecs, buildCases } from './cases';
import type { RecordedCase } from './cases';

const cases = buildCases();
const byName = new Map<string, RecordedCase>(cases.map((c) => [c.name, c]));

function get(name: string): RecordedCase {
  const c = byName.get(name);
  if (!c) throw new Error(`missing case ${name}`);
  return c;
}

function firstAccepted(c: RecordedCase) {
  const r = c.steps[0]!.result;
  if (!r.ok) throw new Error(`${c.name}: first action rejected (${r.reason})`);
  return r;
}

describe('targeted golden cases', () => {
  it('uses unique names and builds deterministically', () => {
    expect(new Set(cases.map((c) => c.name)).size).toBe(cases.length);
    expect(JSON.stringify(buildCaseSpecs())).toBe(JSON.stringify(buildCaseSpecs()));
  });

  it('starts every case config from DEFAULT_CONFIG and overrides only what a case needs', () => {
    const overrides = new Set(['score-full-board-komi-zero-', 'life-boundary-config-override-']);
    for (const c of cases) {
      const overridden = [...overrides].some((p) => c.name.startsWith(p));
      expect(c.config.repetitionRule).toBe(DEFAULT_CONFIG.repetitionRule);
      if (!overridden) {
        expect(c.config.komi).toBe(DEFAULT_CONFIG.komi);
        expect(c.config.lifeActivationTurn).toBe(DEFAULT_CONFIG.lifeActivationTurn);
      }
    }
    expect(get('score-full-board-komi-zero-9').config.komi).toBe(0);
    expect(get('life-boundary-config-override-9').config.lifeActivationTurn).toBe(2);
  });

  it('covers sizes 9, 13 and 19 for every family', () => {
    const families = new Set(cases.map((c) => c.name.replace(/-\d+$/, '')));
    for (const f of families) {
      for (const s of CASE_SIZES) expect(byName.has(`${f}-${s}`)).toBe(true);
    }
  });

  it('records captures, suicide, own-liberty capture and rejections', () => {
    for (const s of CASE_SIZES) {
      expect(firstAccepted(get(`capture-single-tl-${s}`)).trace.removedByGo).toHaveLength(1);
      expect(firstAccepted(get(`capture-single-br-${s}`)).trace.removedByGo).toHaveLength(1);
      expect(firstAccepted(get(`capture-multi-edge-${s}`)).trace.removedByGo).toHaveLength(2);
      expect(firstAccepted(get(`capture-group-last-liberty-${s}`)).trace.removedByGo).toHaveLength(2);
      expect(firstAccepted(get(`capture-without-own-liberty-${s}`)).trace.removedByGo).toHaveLength(1);
      expect(get(`suicide-single-${s}`).steps[0]!.result).toEqual({ ok: false, reason: 'suicide' });
      expect(get(`suicide-group-${s}`).steps[0]!.result).toEqual({ ok: false, reason: 'suicide' });
      expect(get(`reject-occupied-${s}`).steps[0]!.result).toEqual({ ok: false, reason: 'occupied' });
      const oob = get(`reject-out-of-bounds-${s}`).steps.map((st) => st.result);
      expect(oob).toEqual([
        { ok: false, reason: 'out-of-bounds' },
        { ok: false, reason: 'out-of-bounds' },
      ]);
      const ended = get(`reject-after-game-ended-${s}`).steps.map((st) => st.result);
      expect(ended.slice(2).every((r) => !r.ok && r.reason === 'game-over')).toBe(true);
    }
  });

  it('rejects a superko repeat only when the same player is to move', () => {
    for (const s of CASE_SIZES) {
      const rejected = get(`superko-rejects-repeat-${s}`).steps;
      expect(rejected[0]!.result.ok).toBe(true);
      expect(rejected[1]!.result).toEqual({ ok: false, reason: 'repetition' });
      const allowed = get(`superko-allows-other-mover-${s}`).steps;
      expect(allowed[0]!.result.ok).toBe(true);
      expect(allowed[1]!.result.ok).toBe(true);
    }
  });

  it('records Life births, deaths and after-Life captures', () => {
    for (const s of CASE_SIZES) {
      const own = firstAccepted(get(`life-birth-removes-own-group-${s}`)).trace;
      expect(own.born.length).toBeGreaterThan(0);
      expect(own.removedByGoAfterLife.length).toBeGreaterThan(0);
      for (const corner of ['tl', 'tr', 'bl', 'br']) {
        const c = get(`life-birth-corner-${corner}-${s}`);
        const corners = [0, s - 1, (s - 1) * s, s * s - 1];
        expect(firstAccepted(c).trace.born.some((p) => corners.includes(p))).toBe(true);
        expect(firstAccepted(get(`life-death-edge-${corner}-${s}`)).trace.died.length).toBeGreaterThan(0);
      }
      const both = firstAccepted(get(`life-birth-and-death-${s}`)).trace;
      expect(both.born.length).toBeGreaterThan(0);
      expect(both.died.length).toBeGreaterThan(0);
    }
  });

  it('uses lifeActivationTurn - 1, lifeActivationTurn and lifeActivationTurn + 1 at the boundary', () => {
    const L = DEFAULT_CONFIG.lifeActivationTurn;
    for (const s of CASE_SIZES) {
      for (const kind of ['place', 'pass']) {
        const before = get(`life-boundary-${kind}-before-${s}`);
        const at = get(`life-boundary-${kind}-at-${s}`);
        const after = get(`life-boundary-${kind}-after-${s}`);
        expect([before.turnNumber, at.turnNumber, after.turnNumber]).toEqual([L - 1, L, L + 1]);
        expect(firstAccepted(before).trace.died).toHaveLength(0);
        expect(firstAccepted(at).trace.died.length).toBeGreaterThan(0);
        expect(firstAccepted(after).trace.died.length).toBeGreaterThan(0);
      }
      const o = get(`life-boundary-config-override-${s}`);
      const first = o.steps[0]!.result;
      const second = o.steps[1]!.result;
      expect(first.ok && first.trace.died.length).toBe(0);
      expect(second.ok && second.trace.died.length > 0).toBe(true);
    }
  });

  it('records passes, resignation and scoring', () => {
    for (const s of CASE_SIZES) {
      expect(get(`pass-two-ends-game-${s}`).steps[1]!.result).toMatchObject({ ok: true, status: 'ended' });
      expect(get(`pass-single-${s}`).steps[0]!.result).toMatchObject({ ok: true, consecutivePasses: 1 });
      const after = get(`pass-after-placement-${s}`).steps.map((st) => st.result);
      expect(after[1]).toMatchObject({ ok: true, consecutivePasses: 1 });
      expect(after[2]).toMatchObject({ ok: true, consecutivePasses: 0 });
      expect(get(`resign-${s}`).steps[0]!.result).toMatchObject({
        ok: true,
        status: 'ended',
        result: { winner: 'white', reason: 'resign' },
      });
      expect(get(`resign-${s}`).steps[1]!.result).toEqual({ ok: false, reason: 'game-over' });
      const neutral = get(`score-full-board-neutral-${s}`).steps[1]!.result;
      expect(neutral).toMatchObject({ ok: true, status: 'ended', result: { reason: 'passes' } });
      const zero = get(`score-full-board-komi-zero-${s}`).steps[1]!.result;
      expect(zero).toMatchObject({ ok: true, result: { winner: 'draw' } });
    }
  });
});
