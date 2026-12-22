/** Minimal random source: next() in [0, 1). */
export interface Rng {
  next(): number;
}

/**
 * Masked best selection. `scores[i]` is the score of `candidates[i]`.
 * Non-finite scores are ignored. Finite candidates are visited by descending
 * score (position as stable tie order), legality is checked lazily, and ties
 * with the best legal score are broken with `rng`. Returns the chosen
 * candidate, or `null` when no finite legal candidate exists.
 */
export function selectBest(
  scores: ArrayLike<number>,
  candidates: Int32Array | number[],
  isLegal: (candidate: number) => boolean,
  rng: Rng,
): number | null {
  const order: number[] = [];
  for (let i = 0; i < candidates.length; i++) {
    if (Number.isFinite(scores[i])) order.push(i);
  }
  order.sort((a, b) => scores[b]! - scores[a]! || a - b);

  let k = 0;
  while (k < order.length && !isLegal(candidates[order[k]!]!)) k++;
  if (k === order.length) return null;

  const best = scores[order[k]!]!;
  const tied: number[] = [candidates[order[k]!]!];
  for (let j = k + 1; j < order.length && scores[order[j]!] === best; j++) {
    const c = candidates[order[j]!]!;
    if (isLegal(c)) tied.push(c);
  }
  if (tied.length === 1) return tied[0]!;
  const pick = Math.min(tied.length - 1, Math.floor(rng.next() * tied.length));
  return tied[pick]!;
}
