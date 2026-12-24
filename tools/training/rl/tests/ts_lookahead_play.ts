// Helper for test_lookahead_trainer.py: loads an exported afterstate-value artifact with the shared TypeScript
// loader, builds the network and plays one move with chooseLookaheadMove on a short Engine game.
// Prints {ok, kind, legal, moves} as JSON. Usage: tsx ts_lookahead_play.ts <artifactDir> <boardSize>
import { applyAction, newGame } from '@go-life/engine';
import {
  Mulberry32,
  SIZE_CAP_BYTES,
  buildAfterstateValueModel,
  chooseLookaheadMove,
  fsSource,
  loadArtifact,
} from '@go-life/learned';

const [dir, sizeArg] = process.argv.slice(2);
const size = Number(sizeArg) as 9 | 13 | 19;

const r = await loadArtifact(fsSource(dir!), {
  player: 'rl-bot',
  kind: ['policy-value', 'afterstate-value'],
  sizeCapBytes: SIZE_CAP_BYTES['rl-bot'],
});
if (!r.ok) {
  console.log(JSON.stringify({ ok: false, reason: r.reason, detail: r.detail }));
  process.exit(0);
}
if (r.model.manifest.kind !== 'afterstate-value') {
  console.log(JSON.stringify({ ok: true, kind: r.model.manifest.kind, legal: false, moves: 0 }));
  process.exit(0);
}
const manifest = r.model.manifest;
const model = buildAfterstateValueModel(manifest, r.model.weights);
const rng = new Mulberry32(1);
let state = newGame({ size });
let legal = true;
let moves = 0;
for (let i = 0; i < 4 && state.status === 'playing'; i++) {
  const m = chooseLookaheadMove(state, model, manifest, rng);
  if (m.kind !== 'action') {
    legal = false;
    break;
  }
  const next = applyAction(state, m.action);
  if (!next.ok) {
    legal = false;
    break;
  }
  state = next.state;
  moves++;
}
console.log(JSON.stringify({ ok: true, kind: manifest.kind, legal, moves, search: manifest.search }));
