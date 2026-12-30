/*
 * 实验版：PPO + GAE + 学习型 Critic + 轮换规则对手。
 * 训练产物只写入 _rl_exp，验证通过后再替换站点文件。
 */
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

const SITE = 'D:/gptworks/workroom/水墨作业网站';
const HERE = 'D:/DSworks/_rl_exp';
const HTML = path.join(SITE, 'homework-03.html');
const ENV = process.env;
const EPISODES = Number(ENV.RL_EPISODES || 8000);
const HIDDEN = Number(ENV.RL_HIDDEN || 24);
const VAL_GAMES = Number(ENV.RL_VAL || 120);
const EVAL_GAMES = Number(ENV.RL_EVAL || 300);
const BATCH = Number(ENV.RL_BATCH || 32);
const EPOCHS = Number(ENV.RL_EPOCHS || 2);
const LR = Number(ENV.RL_LR || 0.0015);
const LR_CRITIC = Number(ENV.RL_LR_CRITIC || 0.003);
const MAX_TRAIN_STEPS = Number(ENV.RL_MAX_STEPS || 200);
const CHECKPOINT = Number(ENV.RL_CHECKPOINT || 500);
const SEED = 20261222, TRAIN_SEED = 9001, EVAL_SEED = 777, VAL_SEED = 5551;
const CAP_PENALTY = Number(ENV.RL_CAP_PENALTY || 0.12);

function mulberry32(seed) { let a = seed >>> 0; return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

function buildEngine(seed) {
  const ctx = vm.createContext({ console, setTimeout, clearTimeout, structuredClone });
  vm.runInContext('globalThis.window=globalThis;', ctx);
  for (const f of ['archive-moves.js', 'archive-ai.js', 'rl-agent.js']) vm.runInContext(fs.readFileSync(path.join(SITE, 'assets/showdown', f), 'utf8'), ctx, { filename: f });
  const html = fs.readFileSync(HTML, 'utf8');
  const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map((m) => m[1]).filter((s) => s.trim().length > 1000);
  let inline = scripts[scripts.length - 1];
  const cut = inline.indexOf('/* 音乐取自');
  if (cut < 0) throw new Error('missing music marker');
  inline = inline.slice(0, cut) + '\n;globalThis.__ENGINE={newGame,playMove,switchPlayer,getState:()=>state};';
  ctx.__rand = mulberry32(seed);
  vm.runInContext('Math.random=__rand;', ctx);
  vm.runInContext(inline, ctx, { filename: 'homework-04.inline.js' });
  vm.runInContext('render=function(){};renderLog=function(){};', ctx);
  return { ctx, eng: ctx.__ENGINE, AI: ctx.ArchiveAI, AGENT: ctx.RL_AGENT };
}
const { ctx, eng, AI, AGENT } = buildEngine(SEED);
const { INPUT } = AGENT;
const OFF_V = 0, OFF_W = INPUT, OFF_B1 = INPUT + HIDDEN * INPUT, OFF_W2 = OFF_B1 + HIDDEN, OFF_B2 = OFF_W2 + HIDDEN, TOTAL = OFF_B2 + 1;
const VIN = 10, VC_HIDDEN = HIDDEN, V_OFF_W = VIN, V_OFF_B1 = VIN + VC_HIDDEN * VIN, V_OFF_W2 = V_OFF_B1 + VC_HIDDEN, V_OFF_B2 = V_OFF_W2 + VC_HIDDEN, V_TOTAL = V_OFF_B2 + 1;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const other = (s) => s === 'player' ? 'foe' : 'player';

class Actor {
  constructor(rng, theta) {
    this.theta = theta || new Float64Array(TOTAL);
    this.v = this.theta.subarray(OFF_V, OFF_W);
    this.W = []; for (let k = 0; k < HIDDEN; k++) this.W.push(this.theta.subarray(OFF_W + k * INPUT, OFF_W + (k + 1) * INPUT));
    this.b1 = this.theta.subarray(OFF_B1, OFF_W2);
    this.w2 = this.theta.subarray(OFF_W2, OFF_B2);
    this.b2 = this.theta.subarray(OFF_B2, TOTAL);
    if (!theta) {
      const rn = () => (rng() + rng() + rng() + rng() - 2) * 0.6;
      for (let k = 0; k < HIDDEN; k++) { for (let i = 0; i < INPUT; i++) this.W[k][i] = rn() * 0.08; this.w2[k] = rn() * 0.04; }
      this.v[11] = 0.85; this.v[13] = 0.30; this.v[15] = 0.45; this.v[17] = -0.45; this.v[18] = -0.20; this.v[12] = 0.15;
    }
  }
  forward(X) {
    const logits = [], hidden = [], probs = [];
    for (const x of X) {
      let z = this.b2[0]; for (let i = 0; i < INPUT; i++) z += this.v[i] * x[i];
      const h = new Array(HIDDEN);
      for (let k = 0; k < HIDDEN; k++) { let u = this.b1[k]; const row = this.W[k]; for (let i = 0; i < INPUT; i++) u += row[i] * x[i]; h[k] = Math.tanh(u); z += this.w2[k] * h[k]; }
      logits.push(z); hidden.push(h);
    }
    const mx = Math.max(...logits), ex = logits.map((z) => Math.exp(z - mx)), sum = ex.reduce((a, b) => a + b, 0);
    for (const e of ex) probs.push(e / sum);
    return { logits, hidden, probs };
  }
}
class Critic {
  constructor(rng, theta) {
    this.theta = theta || new Float64Array(V_TOTAL);
    this.v = this.theta.subarray(0, VIN);
    this.W = []; for (let k = 0; k < VC_HIDDEN; k++) this.W.push(this.theta.subarray(V_OFF_W + k * VIN, V_OFF_W + (k + 1) * VIN));
    this.b1 = this.theta.subarray(V_OFF_B1, V_OFF_W2);
    this.w2 = this.theta.subarray(V_OFF_W2, V_OFF_B2);
    this.b2 = this.theta.subarray(V_OFF_B2, V_TOTAL);
    if (!theta) { for (let k = 0; k < VC_HIDDEN; k++) { for (let i = 0; i < VIN; i++) this.W[k][i] = (rng() - 0.5) * 0.08; this.w2[k] = (rng() - 0.5) * 0.04; } }
  }
  forward(x) {
    let z = this.b2[0]; for (let i = 0; i < VIN; i++) z += this.v[i] * x[i];
    const h = new Array(VC_HIDDEN);
    for (let k = 0; k < VC_HIDDEN; k++) { let u = this.b1[k]; const row = this.W[k]; for (let i = 0; i < VIN; i++) u += row[i] * x[i]; h[k] = Math.tanh(u); z += this.w2[k] * h[k]; }
    return { value: z, hidden: h };
  }
}

const actor = new Actor(mulberry32(1337));
const critic = new Critic(mulberry32(7331));
if (ENV.RL_INIT) {
  const box = {}; box.window = box;
  vm.runInNewContext(fs.readFileSync(ENV.RL_INIT, 'utf8') + '\n;globalThis.__W=window.RL_POLICY;', box);
  const w = box.__W;
  if (w.input !== INPUT || w.hidden !== HIDDEN) throw new Error('RL_INIT dimensions mismatch');
  actor.v.set(w.v);
  for (let k = 0; k < HIDDEN; k++) { actor.W[k].set(w.W[k]); actor.w2[k] = w.w2[k]; actor.b1[k] = w.b1[k]; }
  actor.b2[0] = w.b2 || 0;
  console.log('initialised actor from', ENV.RL_INIT, 'hidden', w.hidden);
}
const aM = new Float64Array(TOTAL), aV = new Float64Array(TOTAL), cM = new Float64Array(V_TOTAL), cV = new Float64Array(V_TOTAL);
let adamStepsA = 0;
const trainRng = mulberry32(TRAIN_SEED);
const setTrainRng = () => { ctx.__rand = mulberry32(SEED); vm.runInContext('Math.random=__rand;', ctx); };
// Use a dedicated RNG stream for action sampling. Math.random in the engine controls crits only.
const actionRng = mulberry32(4441);
function randomReset() { ctx.__rand = mulberry32(SEED); vm.runInContext('Math.random=__rand;', ctx); }
function phi(s) { return (s.player.team.reduce((a, p) => a + Math.max(0, p.hp) / p.maxhp, 0) - s.foe.team.reduce((a, p) => a + Math.max(0, p.hp) / p.maxhp, 0)) / 6; }
function valueFeatures(s) {
  const me = s.player, o = s.foe, p = me.team[me.active], q = o.team[o.active];
  const myHp = me.team.reduce((a, m) => a + Math.max(0, m.hp) / m.maxhp, 0) / 3;
  const opHp = o.team.reduce((a, m) => a + Math.max(0, m.hp) / m.maxhp, 0) / 3;
  const myAlive = me.team.filter((m) => m.hp > 0).length, opAlive = o.team.filter((m) => m.hp > 0).length;
  return [1, clamp(p.hp / p.maxhp, 0, 1), clamp(q.hp / q.maxhp, 0, 1), clamp(myHp - opHp, -1, 1), myAlive / 3, opAlive / 3, p.stats.spe / Math.max(1, p.stats.spe + q.stats.spe), clamp(((p.boost || 0) - (q.boost || 0)) / 4, -1, 1), clamp((s.turn || 1) / 30, 0, 1), clamp((myAlive - opAlive) / 3, -1, 1)];
}
function pickIndex(probs, rng) { let r = rng(), acc = 0; for (let i = 0; i < probs.length; i++) { acc += probs[i]; if (r <= acc) return i; } return probs.length - 1; }
function actorBackward(out, coeffs, grad) {
  for (let a = 0; a < out.logits.length; a++) {
    const c = coeffs[a]; if (!c) continue;
    const x = out.X[a], h = out.hidden[a];
    grad[OFF_B2] += c;
    for (let i = 0; i < INPUT; i++) grad[OFF_V + i] += c * x[i];
    for (let k = 0; k < HIDDEN; k++) {
      grad[OFF_W2 + k] += c * h[k];
      const dz = c * actor.w2[k] * (1 - h[k] * h[k]);
      grad[OFF_B1 + k] += dz;
      const off = OFF_W + k * INPUT; for (let i = 0; i < INPUT; i++) grad[off + i] += dz * x[i];
    }
  }
}
function criticBackward(out, d, grad) {
  grad[V_OFF_B2] += d;
  for (let i = 0; i < VIN; i++) grad[i] += d * out.x[i];
  for (let k = 0; k < VC_HIDDEN; k++) {
    grad[V_OFF_W2 + k] += d * out.hidden[k];
    const dz = d * critic.w2[k] * (1 - out.hidden[k] * out.hidden[k]);
    grad[V_OFF_B1 + k] += dz;
    const off = V_OFF_W + k * VIN; for (let i = 0; i < VIN; i++) grad[off + i] += dz * out.x[i];
  }
}
function adamActor(g, lr) {
  adamStepsA++;
  const bc1 = 1 - 0.9 ** adamStepsA, bc2 = 1 - 0.999 ** adamStepsA;
  for (let q = 0; q < TOTAL; q++) {
    const gq = g[q] - (q >= OFF_W && q < OFF_B2 ? 0.00001 * actor.theta[q] : 0);
    aM[q] = 0.9 * aM[q] + 0.1 * gq; aV[q] = 0.999 * aV[q] + 0.001 * gq * gq;
    actor.theta[q] += lr * (aM[q] / bc1) / (Math.sqrt(aV[q] / bc2) + 1e-8);
  }
}
function adamCritic(g, lr) {
  const bc1 = 1 - 0.9 ** adamStepsA, bc2 = 1 - 0.999 ** adamStepsA;
  for (let q = 0; q < V_TOTAL; q++) {
    const gq = clamp(g[q], -5, 5) + 0.00001 * critic.theta[q]; // gradient descent with tiny L2
    cM[q] = 0.9 * cM[q] + 0.1 * gq; cV[q] = 0.999 * cV[q] + 0.001 * gq * gq;
    critic.theta[q] -= lr * (cM[q] / bc1) / (Math.sqrt(cV[q] / bc2) + 1e-8);
  }
}

function evaluate(mode, games, seed) {
  const saved = ctx.__rand;
  let evalRng;
  if (mode === 'random') evalRng = mulberry32(seed + 1000); else { evalRng = mulberry32(seed); ctx.__rand = evalRng; vm.runInContext('Math.random=__rand;', ctx); }
  let wins = 0, losses = 0, draws = 0, cap = 0, steps = 0, switches = 0, moves = 0;
  for (let i = 0; i < games; i++) {
    // newGame consumes four Math.random calls; in random mode keep crit stream deterministic too.
    eng.newGame(); let s = eng.getState(); let st = 0;
    while (!s.ended && st < 200) {
      const forced = !!s.awaitingSwitch;
      let acts = AGENT.candidateActions(s, 'player', forced);
      if (!acts.length) break;
      let chosen;
      if (mode === 'random') chosen = Math.floor(evalRng() * acts.length);
      else { const out = actor.forward(AGENT.makeFeatureMatrix(s, 'player', AI.decide(s, 'player') || { ranked: [], score: 0 }, acts)); chosen = 0; for (let j = 1; j < out.logits.length; j++) if (out.logits[j] > out.logits[chosen]) chosen = j; }
      const a = acts[chosen]; if (a.kind === 'switch') switches++; else moves++;
      if (forced) eng.switchPlayer(a.index); else if (a.kind === 'move') eng.playMove(a.index); else eng.switchPlayer(a.index);
      s = eng.getState(); st++;
    }
    steps += st;
    if (s.winner === 'player') wins++; else if (s.winner === 'foe') losses++; else if (s.winner === 'draw') draws++; else cap++;
  }
  ctx.__rand = saved; vm.runInContext('Math.random=__rand;', ctx);
  return { mode, games, seeds: seed, wins, losses, draws, cap, winRate: wins / games, nonLossRate: (wins + draws) / games, avgSteps: steps / games, moves, switches };
}

const gamma = Number(ENV.RL_GAMMA || 0.99), lambda = Number(ENV.RL_LAMBDA || 0.95);
const ENT_START = Number(ENV.RL_ENT_START || 0.016), ENT_END = Number(ENV.RL_ENT_END || 0.001), CLIP = Number(ENV.RL_CLIP || 0.2);
const stats = { episodes: [], trainedEpisodes: EPISODES, seed: SEED, algorithm: 'PPO-clip + GAE(lambda) + learned MLP critic + entropy bonus + Adam', opponent: 'ArchiveAI fixed rule bot during training', reward: 'potential shaping + terminal win/loss; cap penalty for training truncation', hyper: { hidden: HIDDEN, criticHidden: VC_HIDDEN, batchEpisodes: BATCH, ppoEpochs: EPOCHS, lr: LR, criticLr: LR_CRITIC, gamma, lambda, clip: CLIP, entropy: [ENT_START, ENT_END], trainStepCap: MAX_TRAIN_STEPS, capPenalty: CAP_PENALTY, validationGames: VAL_GAMES, validationSeed: VAL_SEED, evalGames: EVAL_GAMES, evalSeed: EVAL_SEED } };
const t0 = Date.now();
randomReset();
let totalSteps = 0, totalDecisions = 0, winsInWindow = [], bestTheta = null, bestCritic = null, bestVal = null, bestScore = -Infinity;

for (let batchStart = 1; batchStart <= EPISODES; batchStart += BATCH) {
  const batchSize = Math.min(BATCH, EPISODES - batchStart + 1);
  const batch = [];
  let batchWins = 0;
  for (let b = 0; b < batchSize; b++) {
    eng.newGame(); let s = eng.getState(); let steps = 0; const traj = [];
    while (!s.ended && steps < MAX_TRAIN_STEPS) {
      const forced = !!s.awaitingSwitch;
      const acts = AGENT.candidateActions(s, 'player', forced);
      if (!acts.length) break;
      const plan = AI.decide(s, 'player') || { ranked: [], score: 0 };
      const X = AGENT.makeFeatureMatrix(s, 'player', plan, acts);
      const out = actor.forward(X);
      const chosen = pickIndex(out.probs, actionRng);
      const vf = valueFeatures(s); const vOld = critic.forward(vf).value;
      const before = phi(s), a = acts[chosen];
      if (forced) eng.switchPlayer(a.index); else if (a.kind === 'move') eng.playMove(a.index); else eng.switchPlayer(a.index);
      const after = eng.getState(); steps++;
      let reward = phi(after) - before; let terminal = false;
      if (after.ended) { reward += after.winner === 'player' ? 1 : after.winner === 'foe' ? -1 : 0; terminal = true; }
      if (!terminal && steps >= MAX_TRAIN_STEPS) { reward -= CAP_PENALTY; terminal = true; }
      traj.push({ X, chosen, oldLogp: Math.log(Math.max(1e-12, out.probs[chosen])), vf, vOld, reward, terminal, steps });
      s = after;
    }
    if (s.winner === 'player') batchWins++;
    // GAE + returns
    let nextV = 0, nextAdv = 0;
    for (let t = traj.length - 1; t >= 0; t--) {
      const tr = traj[t]; const nonTerm = tr.terminal ? 0 : 1;
      const delta = tr.reward + gamma * nextV * nonTerm - tr.vOld;
      const adv = delta + gamma * lambda * nonTerm * nextAdv;
      tr.adv = adv; tr.ret = adv + tr.vOld;
      nextAdv = adv; nextV = tr.vOld;
    }
    batch.push(...traj); totalSteps += steps; totalDecisions += traj.length;
  }
  winsInWindow.push(batchWins / batchSize); if (winsInWindow.length > 20) winsInWindow.shift();
  // Normalize advantages across the on-policy batch (zero mean, unit variance).
  const nT = batch.length; let meanA = 0, varA = 0; for (const tr of batch) meanA += tr.adv; meanA /= Math.max(1, nT);
  for (const tr of batch) varA += (tr.adv - meanA) ** 2; const stdA = Math.sqrt(varA / Math.max(1, nT) + 1e-8);
  for (const tr of batch) tr.advN = clamp((tr.adv - meanA) / (stdA + 1e-8), -5, 5);
  const progress = Math.min(1, batchStart / EPISODES);
  const entCoef = ENT_START + (ENT_END - ENT_START) * progress;
  const lrNow = LR * Math.min(1, 0.2 + 0.8 * (1 - progress));
  for (let epoch = 0; epoch < EPOCHS; epoch++) {
    // Shuffle transition order and update actor/critic in minibatches.
    for (let i = nT - 1; i > 0; i--) { const j = Math.floor(actionRng() * (i + 1)); const tmp = batch[i]; batch[i] = batch[j]; batch[j] = tmp; }
    const MB = 256;
    for (let start = 0; start < nT; start += MB) {
      const end = Math.min(nT, start + MB), m = end - start;
      const gA = new Float64Array(TOTAL), gC = new Float64Array(V_TOTAL);
      for (let j = start; j < end; j++) {
        const tr = batch[j]; const out = actor.forward(tr.X); out.X = tr.X;
        const p = out.probs, plen = p.length, adv = tr.advN;
        let H = 0; for (let z = 0; z < plen; z++) H -= p[z] * Math.log(Math.max(1e-12, p[z]));
        const logp = Math.log(Math.max(1e-12, p[tr.chosen])); const ratio = Math.exp(clamp(logp - tr.oldLogp, -8, 8));
        let factor;
        if (adv >= 0) factor = ratio > 1 + CLIP ? 0 : ratio * adv; else factor = ratio < 1 - CLIP ? 0 : ratio * adv;
        const coeffs = new Array(plen);
        for (let z = 0; z < plen; z++) coeffs[z] = factor * ((z === tr.chosen ? 1 : 0) - p[z]) + entCoef * (-p[z] * (Math.log(Math.max(1e-12, p[z])) + H));
        actorBackward(out, coeffs, gA);
        const co = critic.forward(tr.vf); co.x = tr.vf; const err = co.value - tr.ret; criticBackward(co, err, gC);
      }
      for (let q = 0; q < TOTAL; q++) gA[q] /= m;
      for (let q = 0; q < V_TOTAL; q++) gC[q] /= m;
      adamActor(gA, lrNow); adamCritic(gC, LR_CRITIC);
    }
  }
  const ep = batchStart + batchSize - 1;
  if (ep % CHECKPOINT < BATCH || ep === EPISODES) {
    const trainWin = winsInWindow.reduce((a, b) => a + b, 0) / winsInWindow.length;
    console.log(`ep ${ep}/${EPISODES} | train winrate(last ${Math.min(20, winsInWindow.length)} batches) ${(trainWin * 100).toFixed(1)}% | actorLossN ${nT} | ${((Date.now() - t0) / 1000).toFixed(1)}s`);
    stats.episodes.push({ ep, trainWinrate: trainWin, seconds: (Date.now() - t0) / 1000, lr: lrNow, entCoef });
    if (ep % CHECKPOINT < BATCH || ep === EPISODES) {
      const val = evaluate('rl', VAL_GAMES, VAL_SEED);
      const score = val.wins / val.games + 0.5 * val.draws / val.games;
      console.log(`   validation(seed ${VAL_SEED}, ${VAL_GAMES} games): W ${val.wins} L ${val.losses} D ${val.draws} cap ${val.cap} score ${score.toFixed(4)}`);
      stats.episodes[stats.episodes.length - 1].validation = val;
      if (score > bestScore) { bestScore = score; bestTheta = actor.theta.slice(); bestCritic = critic.theta.slice(); bestVal = { ...val, score, episode: ep }; console.log(`   new best at ep ${ep}: score ${score.toFixed(4)}`); }
    }
  }
}
if (bestTheta) { actor.theta.set(bestTheta); if (bestCritic) critic.theta.set(bestCritic); }
const evalRl = evaluate('rl', EVAL_GAMES, EVAL_SEED);
const evalRandom = evaluate('random', EVAL_GAMES, EVAL_SEED);
setTrainRng();
console.log('BEST VAL', bestVal); console.log('FINAL EVAL RL', evalRl); console.log('RANDOM', evalRandom);
stats.bestValidation = bestVal;
stats.eval = { rlGreedy: evalRl, randomPolicy: evalRandom };
stats.evalProtocol = { fixedOpponent: 'ArchiveAI', evaluationGames: EVAL_GAMES, evalSeed: EVAL_SEED, stepCap: 200, validationGames: VAL_GAMES, validationSeed: VAL_SEED, note: 'checkpoint selected by separate validation seed; eval seed only used at end' };
stats.training = { episodes: EPISODES, totalSteps, totalDecisions, seconds: (Date.now() - t0) / 1000, selectedEpisode: bestVal ? bestVal.episode : null, validationScore: bestScore };
stats.network = { input: INPUT, hidden: HIDDEN, residualLinear: true, policyParameters: TOTAL, criticParameters: V_TOTAL };
const r6 = (x) => +Number(x).toFixed(6);
const weights = { input: INPUT, hidden: HIDDEN, v: Array.from(actor.v, r6), W: actor.W.map((row) => Array.from(row, r6)), b1: Array.from(actor.b1, r6), w2: Array.from(actor.w2, r6), b2: r6(actor.b2[0]) };
const tag = ENV.RL_TAG || 'ppo';
fs.writeFileSync(path.join(HERE, 'policy_' + tag + '.js'), '/* RL policy candidate: PPO, residual 26-' + HIDDEN + '-1 tanh network. Generated by _rl_exp/train_ppo.mjs */\nwindow.RL_POLICY = ' + JSON.stringify(weights) + ';\n', 'utf8');
fs.writeFileSync(path.join(HERE, 'report_' + tag + '.json'), JSON.stringify(stats, null, 2) + '\n', 'utf8');
console.log(`saved candidate ${tag} weights=${TOTAL} in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
