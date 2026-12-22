import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { applyAction } from '@go-life/engine';
import {
  buildLatencyPositions,
  loadLatencyFixture,
  measureAgentLatency,
  parseLatencyArgs,
  percentile,
  referenceMachine,
  resolveLatencyBudget,
  runLatencyBenchmark,
  writeFixtureModels,
} from './latency';

describe('latency statistics and settings', () => {
  it('computes median and p95', () => {
    expect(percentile([5, 1, 3], 0.5)).toBe(3);
    expect(percentile([1, 2, 3, 4], 0.5)).toBe(2.5);
    expect(percentile(Array.from({ length: 101 }, (_, i) => i), 0.95)).toBeCloseTo(95);
    expect(() => percentile([], 0.5)).toThrow();
  });

  it('defaults to 100 ms and rejects budgets above 300', () => {
    expect(resolveLatencyBudget()).toBe(100);
    expect(resolveLatencyBudget(300)).toBe(300);
    expect(() => resolveLatencyBudget(301)).toThrow(/300/);
    expect(() => resolveLatencyBudget(0)).toThrow();
    expect(() => parseLatencyArgs(['--latency-budget', '400'])).toThrow();
  });

  it('flags over budget from the p95 and records the machine', () => {
    const positions = buildLatencyPositions(loadLatencyFixture()).slice(0, 2);
    let t = 0;
    const clock = (): number => (t += 1); // each timed call reads the clock twice: 1 ms per call
    const agent = (): { type: 'pass' } => ({ type: 'pass' });
    const fast = measureAgentLatency('evo-bot', agent, positions, { budgetMs: 5, repetitions: 3, now: clock });
    expect(fast.p95Ms).toBe(1);
    expect(fast.overBudget).toBe(false);
    const slow = measureAgentLatency('evo-bot', agent, positions, { budgetMs: 0.5, repetitions: 3, now: clock });
    expect(slow.overBudget).toBe(true);
    const m = referenceMachine();
    expect(m.logicalCores).toBeGreaterThan(0);
    expect(m.node).toMatch(/^v\d+/);
  });
});

describe('latency fixture', () => {
  it('has 30 19x19 positions, 10 per phase, that replay through the Engine', () => {
    const fixture = loadLatencyFixture();
    const positions = buildLatencyPositions(fixture);
    expect(positions).toHaveLength(30);
    for (const phase of ['early', 'middle', 'late'] as const) {
      expect(positions.filter((p) => p.phase === phase)).toHaveLength(10);
    }
    expect(positions.every((p) => p.state.config.size === 19 && p.state.status === 'playing')).toBe(true);
    const late = positions.filter((p) => p.phase === 'late');
    expect(late.every((p) => p.state.turnNumber >= 150)).toBe(true);
    expect(applyAction(positions[0]!.state, { type: 'pass' }).ok).toBe(true);
  });
});

describe('latency benchmark', () => {
  let dir: string;
  beforeAll(async () => {
    dir = await mkdtemp(join(tmpdir(), 'gl-latency-test-'));
    await writeFixtureModels(dir);
  });
  afterAll(async () => {
    await rm(dir, { recursive: true, force: true });
  });

  it('measures both learned players on the fixture artifacts', async () => {
    const report = await runLatencyBenchmark({ modelsDir: dir, repetitions: 1 });
    expect(report.players.map((p) => p.player)).toEqual(['rl-bot', 'evo-bot']);
    for (const p of report.players) {
      expect(p.samples).toBe(30);
      expect(p.p95Ms).toBeGreaterThanOrEqual(p.medianMs);
      expect(p.overBudget).toBe(p.p95Ms > 100);
    }
    expect(report.referenceMachine.cpu.length).toBeGreaterThan(0);
  }, 120_000);
});
