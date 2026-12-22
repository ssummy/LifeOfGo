import { findAllGroups, getNeighborTable, lifeGeneration, scoreArea } from '@go-life/engine';
import type { Action, GameState, Group, Team, TurnTrace } from '@go-life/engine';

/** Smallest and largest allowed feature count in `feat-v1/L`. */
export const FEAT_V1_MIN_L = 20;
export const FEAT_V1_MAX_L = 50;

/** Ordered feature table. `featureSetVersion` `feat-v1/L` selects the first `L` entries. */
export const FEATURE_TABLE: ReadonlyArray<{ index: number; name: string }> = [
  'own_count',
  'enemy_count',
  'born_own',
  'born_enemy',
  'died_own',
  'died_enemy',
  'surv_own',
  'surv_enemy',
  'captured_by_placement',
  'own_groups',
  'enemy_groups',
  'own_liberties',
  'enemy_liberties',
  'own_atari_stones',
  'enemy_atari_stones',
  'own_territory',
  'enemy_territory',
  'own_center_proximity',
  'enemy_center_proximity',
  'is_pass',
  'own_count_sq',
  'enemy_count_sq',
  'own_lost_after_life',
  'enemy_lost_after_life',
  'own_two_liberty_stones',
  'enemy_two_liberty_stones',
  'own_largest_group',
  'enemy_largest_group',
  'own_survive_next_gen',
  'enemy_survive_next_gen',
  'own_born_next_gen',
  'enemy_born_next_gen',
  'own_min_liberties',
  'enemy_min_liberties',
  'own_edge_stones',
  'enemy_edge_stones',
  'own_frontier',
  'enemy_frontier',
  'contested_empty',
  'own_viable_density',
  'enemy_viable_density',
  'move_center_proximity',
  'move_friendly_neighbors',
  'move_enemy_neighbors',
  'move_group_liberties',
  'move_survived',
  'pass_x_turn',
  'pass_x_territory_diff',
  'own_count_x_turn',
  'enemy_count_x_turn',
].map((name, index) => ({ index, name }));

export const FEATURE_COUNT = FEATURE_TABLE.length;

/**
 * Writes the first `L` features of the move `action` into `out` (length >= L).
 * `pre` is the state before the move, `next` the state after full resolution and
 * `trace` the Engine trace of that resolution. `me` is `pre.toMove`.
 * Pure: reads its inputs only.
 */
export function extractFeatures(
  pre: GameState,
  next: GameState,
  trace: TurnTrace,
  action: Action,
  L: number,
  out: Float64Array,
): void {
  if (!Number.isInteger(L) || L < FEAT_V1_MIN_L || L > FEAT_V1_MAX_L) {
    throw new RangeError(`feature count ${L} outside ${FEAT_V1_MIN_L}..${FEAT_V1_MAX_L}`);
  }
  const f = computeAll(pre, next, trace, action);
  for (let i = 0; i < L; i++) out[i] = f[i]!;
}

function computeAll(pre: GameState, next: GameState, trace: TurnTrace, action: Action): Float64Array {
  const f = new Float64Array(FEATURE_COUNT);
  const me: Team = pre.toMove;
  const meCell = me === 'black' ? 1 : 2;
  const enCell = 3 - meCell;
  const board = next.board;
  const size = pre.config.size;
  const N = size * size;
  const table = getNeighborTable(size);
  const orth = table.orthogonal;
  const moore = table.moore;
  const c = (size - 1) / 2;
  const maxDist = Math.hypot(c, c);
  const prox = (p: number): number => 1 - Math.hypot((p % size) - c, Math.floor(p / size) - c) / maxDist;

  const isPass = action.type === 'pass' ? 1 : 0;
  const placed = action.type === 'place' ? action.point : -1;
  const turnFrac = Math.min(1, pre.turnNumber / (2 * N));

  // Own/enemy indexed [own, enemy].
  const count = [0, 0];
  const edge = [0, 0];
  const centerProx = [0, 0];
  const viable = [0, 0];
  const frontier = [0, 0];
  let contested = 0;
  for (let p = 0; p < N; p++) {
    const v = board[p]!;
    if (v === 0) {
      let adjMe = false;
      let adjEn = false;
      for (const n of orth[p]!) {
        if (board[n] === meCell) adjMe = true;
        else if (board[n] === enCell) adjEn = true;
      }
      if (adjMe) frontier[0]!++;
      if (adjEn) frontier[1]!++;
      if (adjMe && adjEn) contested++;
      continue;
    }
    const k = v === meCell ? 0 : 1;
    count[k]!++;
    centerProx[k]! += prox(p);
    if (orth[p]!.length < 4) edge[k]!++;
    let friendly = 0;
    for (const n of moore[p]!) if (board[n] === v) friendly++;
    if (friendly === 2 || friendly === 3) viable[k]!++;
  }

  // Groups.
  const groups = findAllGroups(board, table);
  const nGroups = [0, 0];
  const libs = [0, 0];
  const atari = [0, 0];
  const two = [0, 0];
  const largest = [0, 0];
  const minLib = [Infinity, Infinity];
  let placedGroup: Group | null = null;
  for (const g of groups) {
    const k = g.team === meCell ? 0 : 1;
    const l = g.liberties.length;
    nGroups[k]!++;
    libs[k]! += l;
    if (l === 1) atari[k]! += g.stones.length;
    else if (l === 2) two[k]! += g.stones.length;
    if (g.stones.length > largest[k]!) largest[k] = g.stones.length;
    if (l < minLib[k]!) minLib[k] = l;
    if (placed >= 0 && g.team === meCell && g.stones.includes(placed)) placedGroup = g;
  }

  // Life outcomes from the trace.
  const lifeActive = pre.turnNumber >= pre.config.lifeActivationTurn;
  const afterLife = lifeActive && (trace.born.length > 0 || trace.removedByGoAfterLife.length > 0)
    ? lifeGeneration(trace.afterStep2)
    : trace.afterStep2;
  const born = [0, 0];
  for (const p of trace.born) born[afterLife[p] === meCell ? 0 : 1]!++;
  const died = [0, 0];
  const diedSet = new Set<number>(trace.died);
  for (const p of trace.died) died[trace.afterStep2[p] === meCell ? 0 : 1]!++;
  const surv = [0, 0];
  for (let p = 0; p < N; p++) {
    const v = trace.afterStep2[p]!;
    if (v !== 0 && !diedSet.has(p)) surv[v === meCell ? 0 : 1]!++;
  }
  const lost = [0, 0];
  for (const p of trace.removedByGoAfterLife) lost[afterLife[p] === meCell ? 0 : 1]!++;

  // One more generation.
  const gen = lifeGeneration(board);
  const surviveNext = [0, 0];
  const bornNext = [0, 0];
  for (let p = 0; p < N; p++) {
    const v = board[p]!;
    const g = gen[p]!;
    if (v !== 0) {
      if (g === v) surviveNext[v === meCell ? 0 : 1]!++;
    } else if (g !== 0) {
      bornNext[g === meCell ? 0 : 1]!++;
    }
  }

  const score = scoreArea(next);
  const own = me === 'black' ? score.black : score.white;
  const enemy = me === 'black' ? score.white : score.black;
  const terrOwn = own.area / N;
  const terrEnemy = enemy.area / N;

  const ownCount = count[0]! / N;
  const enemyCount = count[1]! / N;

  f[0] = ownCount;
  f[1] = enemyCount;
  f[2] = born[0]! / N;
  f[3] = born[1]! / N;
  f[4] = died[0]! / N;
  f[5] = died[1]! / N;
  f[6] = surv[0]! / N;
  f[7] = surv[1]! / N;
  f[8] = trace.removedByGo.length / N;
  f[9] = nGroups[0]! / (N / 4);
  f[10] = nGroups[1]! / (N / 4);
  f[11] = libs[0]! / N;
  f[12] = libs[1]! / N;
  f[13] = atari[0]! / N;
  f[14] = atari[1]! / N;
  f[15] = terrOwn;
  f[16] = terrEnemy;
  f[17] = centerProx[0]! / N;
  f[18] = centerProx[1]! / N;
  f[19] = isPass;
  f[20] = ownCount * ownCount;
  f[21] = enemyCount * enemyCount;
  f[22] = lost[0]! / N;
  f[23] = lost[1]! / N;
  f[24] = two[0]! / N;
  f[25] = two[1]! / N;
  f[26] = largest[0]! / N;
  f[27] = largest[1]! / N;
  f[28] = surviveNext[0]! / N;
  f[29] = surviveNext[1]! / N;
  f[30] = bornNext[0]! / N;
  f[31] = bornNext[1]! / N;
  f[32] = nGroups[0]! > 0 ? Math.min(minLib[0]!, 4) / 4 : 0;
  f[33] = nGroups[1]! > 0 ? Math.min(minLib[1]!, 4) / 4 : 0;
  f[34] = edge[0]! / N;
  f[35] = edge[1]! / N;
  f[36] = frontier[0]! / N;
  f[37] = frontier[1]! / N;
  f[38] = contested / N;
  f[39] = viable[0]! / N;
  f[40] = viable[1]! / N;

  const survived = placed >= 0 && board[placed] === meCell;
  if (placed >= 0) {
    f[41] = prox(placed);
    let fr = 0;
    let en = 0;
    for (const n of moore[placed]!) {
      if (board[n] === meCell) fr++;
      else if (board[n] === enCell) en++;
    }
    f[42] = fr / 8;
    f[43] = en / 8;
    f[44] = survived && placedGroup ? Math.min(placedGroup.liberties.length, 8) / 8 : 0;
    f[45] = survived ? 1 : 0;
  }
  f[46] = isPass * turnFrac;
  f[47] = isPass * (terrOwn - terrEnemy);
  f[48] = ownCount * turnFrac;
  f[49] = enemyCount * turnFrac;
  return f;
}
