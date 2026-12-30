import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
const SITE = 'D:/gptworks/workroom/水墨作业网站';
function mulberry32(seed) { let a = seed >>> 0; return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const ctx = vm.createContext({ console, setTimeout, clearTimeout, structuredClone });
vm.runInContext('globalThis.window=globalThis;', ctx);
for (const f of ['archive-moves.js', 'archive-ai.js', 'rl-agent.js']) vm.runInContext(fs.readFileSync(path.join(SITE, 'assets/showdown', f), 'utf8'), ctx, { filename: f });
let inline = fs.readFileSync(path.join(SITE, 'homework-03.html'), 'utf8');
inline = [...inline.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map((m) => m[1]).filter((s) => s.trim().length > 1000).pop();
inline = inline.slice(0, inline.indexOf('/* 音乐取自')) + '\n;globalThis.__ENGINE={newGame,playMove,switchPlayer,getState:()=>state};';
ctx.__rand = mulberry32(1); vm.runInContext('Math.random=__rand;', ctx);
vm.runInContext(inline, ctx, { filename: 'homework-04.inline.js' });
vm.runInContext('render=function(){};renderLog=function(){};', ctx);
const { eng, AI, RL_AGENT: AGENT } = { eng: ctx.__ENGINE, AI: ctx.ArchiveAI, RL_AGENT: ctx.RL_AGENT };
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
function forward(w, X) {
  const logits = [];
  for (const x of X) {
    let z = w.b2 || 0;
    for (let i = 0; i < w.input; i++) z += w.v[i] * x[i];
    for (let k = 0; k < w.hidden; k++) { let u = w.b1[k]; const row = w.W[k]; for (let i = 0; i < w.input; i++) u += row[i] * x[i]; z += w.w2[k] * Math.tanh(u); }
    logits.push(z);
  }
  return logits;
}
function loadPolicy(file) {
  const code = fs.readFileSync(file, 'utf8');
  const sandbox = {}; sandbox.window = sandbox; vm.runInNewContext(code + '\n;globalThis.__W=window.RL_POLICY;', sandbox); return sandbox.__W;
}
function evaluate(w, games, seed) {
  const orig = ctx.__rand; const evalRng = mulberry32(seed); ctx.__rand = evalRng; vm.runInContext('Math.random=__rand;', ctx);
  let wins = 0, losses = 0, draws = 0, cap = 0, steps = 0, moves = 0, switches = 0;
  for (let i = 0; i < games; i++) {
    eng.newGame(); let s = eng.getState(), st = 0;
    while (!s.ended && st < 200) {
      const forced = !!s.awaitingSwitch;
      const acts = AGENT.candidateActions(s, 'player', forced); if (!acts.length) break;
      const plan = AI.decide(s, 'player') || { ranked: [], score: 0 };
      const logits = forward(w, AGENT.makeFeatureMatrix(s, 'player', plan, acts)); let chosen = 0; for (let j = 1; j < logits.length; j++) if (logits[j] > logits[chosen]) chosen = j;
      const a = acts[chosen]; if (a.kind === 'switch') switches++; else moves++;
      if (forced) eng.switchPlayer(a.index); else if (a.kind === 'move') eng.playMove(a.index); else eng.switchPlayer(a.index);
      s = eng.getState(); st++;
    }
    steps += st; if (s.winner === 'player') wins++; else if (s.winner === 'foe') losses++; else if (s.winner === 'draw') draws++; else cap++;
  }
  ctx.__rand = orig; vm.runInContext('Math.random=__rand;', ctx);
  return { games, seed, wins, losses, draws, cap, winRate: +(wins / games).toFixed(4), score: +((wins + 0.5 * draws) / games).toFixed(4), avgSteps: +(steps / games).toFixed(2), moves, switches };
}
function evaluateArchive(games, seed) {
  const orig = ctx.__rand; ctx.__rand = mulberry32(seed); vm.runInContext('Math.random=__rand;', ctx);
  let wins = 0, losses = 0, draws = 0, cap = 0, steps = 0;
  for (let i = 0; i < games; i++) {
    eng.newGame(); let s = eng.getState(), st = 0;
    while (!s.ended && st < 200) {
      const forced = !!s.awaitingSwitch; const plan = AI.decide(s, 'player'); if (!plan) break;
      let top = plan; if (forced) { const c = plan.ranked.filter((q) => q.kind === 'switch' && q.index !== s.player.active); if (!c.length) break; top = c[0]; }
      if (top.kind === 'switch') eng.switchPlayer(top.index); else eng.playMove(top.moveIndex);
      s = eng.getState(); st++;
    }
    steps += st; if (s.winner === 'player') wins++; else if (s.winner === 'foe') losses++; else if (s.winner === 'draw') draws++; else cap++;
  }
  ctx.__rand = orig; vm.runInContext('Math.random=__rand;', ctx);
  return { games, seed, wins, losses, draws, cap, winRate: +(wins / games).toFixed(4), score: +((wins + 0.5 * draws) / games).toFixed(4), avgSteps: +(steps / games).toFixed(2) };
}
const files = process.argv.slice(2);
const GAMES = Number(process.env.RL_EVAL || 300);
const SEEDS = (process.env.RL_SEEDS || '777,5551,4242,2026,31415').split(',').map(Number);
if (process.argv.includes('--archive')) {
  const out = []; let W = 0, L = 0, D = 0, C = 0;
  for (const seed of SEEDS) { const r = evaluateArchive(GAMES, seed); out.push(r); W += r.wins; L += r.losses; D += r.draws; C += r.cap; }
  const n = W + L + D + C;
  console.log(JSON.stringify({ policy: 'ArchiveAI-as-player-vs-ArchiveAI', total: { games: n, wins: W, losses: L, draws: D, cap: C, winRate: +(W / n).toFixed(4), score: +((W + 0.5 * D) / n).toFixed(4) }, perSeed: out }, null, 1));
  process.exit(0);
}
for (const f of files) {
  const w = loadPolicy(f);
  const out = []; let W = 0, L = 0, D = 0, C = 0;
  for (const seed of SEEDS) { const r = evaluate(w, GAMES, seed); out.push(r); W += r.wins; L += r.losses; D += r.draws; C += r.cap; }
  const n = W + L + D + C;
  console.log(JSON.stringify({ policy: path.basename(f), network: [w.input, w.hidden, w.v.length + w.W.length * w.input + w.b1.length + w.w2.length + 1], total: { games: n, wins: W, losses: L, draws: D, cap: C, winRate: +(W / n).toFixed(4), score: +((W + 0.5 * D) / n).toFixed(4) }, perSeed: out }, null, 1));
}
