/**
 * Plays the MCTS search against the old flat Monte Carlo baseline and prints the result.
 * Usage: npx tsx scripts/arena.ts [games=10] [budgetMs=200] [size=9] [maxTurns=60] [opponent=flat|random-policy]
 */
import { applyAction, newGame, scoreArea } from '@go-life/engine';
import type { Action, GameState, Team } from '@go-life/engine';
import { flatSearchBestAction } from '../src/ai/flatSearch';
import { createRng, searchBestAction, tuning } from '../src/ai/search';
import type { SearchOptions } from '../src/ai/search';

type Agent = (s: GameState, o: SearchOptions) => Action;

const games = Number(process.argv[2] ?? 10);
const budgetMs = Number(process.argv[3] ?? 200);
const size = Number(process.argv[4] ?? 9) as 9 | 13 | 19;
const maxTurns = Number(process.argv[5] ?? 60);
/** 'flat' (default) or 'random-policy': the MCTS with policySamples = 1. */
const opponent = process.argv[6] ?? 'flat';
const randomPolicy: Agent = (s, o) => {
  const saved = tuning.policySamples;
  tuning.policySamples = 1;
  try {
    return searchBestAction(s, o);
  } finally {
    tuning.policySamples = saved;
  }
};
const other: Agent = opponent === 'flat' ? flatSearchBestAction : randomPolicy;

function play(black: Agent, white: Agent, seed: number): Team | 'draw' {
  let s = newGame({ size });
  const rng = createRng(seed);
  while (s.status === 'playing' && s.turnNumber <= maxTurns) {
    const agent = s.toMove === 'black' ? black : white;
    let action = agent(s, { budgetMs, rng });
    let r = applyAction(s, action);
    if (!r.ok) {
      action = { type: 'pass' };
      r = applyAction(s, action);
      if (!r.ok) break;
    }
    s = r.state;
  }
  return s.result ? s.result.winner : scoreArea(s).winner;
}

let mctsWins = 0;
let flatWins = 0;
let draws = 0;
for (let g = 0; g < games; g++) {
  const mctsIsBlack = g % 2 === 0;
  const winner = mctsIsBlack
    ? play(searchBestAction, other, g + 1)
    : play(other, searchBestAction, g + 1);
  const mctsTeam: Team = mctsIsBlack ? 'black' : 'white';
  if (winner === 'draw') draws++;
  else if (winner === mctsTeam) mctsWins++;
  else flatWins++;
  console.log(`game ${g + 1}: mcts=${mctsTeam} winner=${winner}`);
}
console.log(`MCTS ${mctsWins} - ${opponent} ${flatWins} (draws ${draws}) @ ${budgetMs}ms, ${size}x${size}, ${maxTurns} turns`);
