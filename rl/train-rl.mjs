/*
 * 作业四 · 离线强化学习训练（纯 Node，无第三方库）
 * 环境：直接以 vm 加载 homework-03.html 的内联 3v3 引擎与 ArchiveAI（规则评分脚本作为固定陪练）。
 * 算法：策略梯度 REINFORCE + 单隐藏层 tanh 残差策略网络 + 学习基线 + 熵正则；Adam 更新。
 * 奖励：势能塑形 = 队伍血量差的变化；终局胜 +1 / 负 -1。规则 AI 的评分只作为输入特征，不参与本网络梯度。
 * 用法：node rl/train-rl.mjs [episodes]
 */
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SITE = path.resolve(HERE, '..');
const HTML = path.join(SITE, 'homework-03.html');
const EPISODES = Number(process.argv[2] || process.env.RL_EPISODES || 4000);
const EVAL_GAMES = Number(process.env.RL_EVAL || 300);

function mulberry32(seed) { let a = seed >>> 0; return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

function buildEngine(seed) {
  const ctx = vm.createContext({ console, setTimeout, clearTimeout, structuredClone });
  vm.runInContext('globalThis.window=globalThis;', ctx);
  vm.runInContext(fs.readFileSync(path.join(SITE, 'assets/showdown/archive-moves.js'), 'utf8'), ctx, { filename: 'archive-moves.js' });
  vm.runInContext(fs.readFileSync(path.join(SITE, 'assets/showdown/archive-ai.js'), 'utf8'), ctx, { filename: 'archive-ai.js' });
  vm.runInContext(fs.readFileSync(path.join(SITE, 'assets/showdown/rl-agent.js'), 'utf8'), ctx, { filename: 'rl-agent.js' });
  const html = fs.readFileSync(HTML, 'utf8');
  const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)].map((m) => m[1]).filter((s) => s.trim().length > 1000);
  let inline = scripts[scripts.length - 1];
  const cut = inline.indexOf('/* 音乐取自');
  if (cut < 0) throw new Error('找不到内联脚本的音乐分隔注释');
  inline = inline.slice(0, cut) + '\n;globalThis.__ENGINE={newGame,playMove,switchPlayer,getState:()=>state,getPlan:()=>state.plan};';
  ctx.__rand = mulberry32(seed);
  vm.runInContext('Math.random=__rand;', ctx);
  vm.runInContext(inline, ctx, { filename: 'homework-04.inline.js' });
  vm.runInContext('render=function(){};renderLog=function(){};', ctx);
  return { ctx, eng: ctx.__ENGINE, AI: ctx.ArchiveAI, AGENT: ctx.RL_AGENT };
}

const { ctx, eng, AI, AGENT } = buildEngine(20261222);
const { INPUT, HIDDEN } = AGENT;
const OFF_V = 0, OFF_W = INPUT, OFF_B1 = INPUT + HIDDEN * INPUT, OFF_W2 = OFF_B1 + HIDDEN, OFF_B2 = OFF_W2 + HIDDEN, TOTAL = OFF_B2 + 1;

class Policy {
  constructor(rng, theta) {
    this.theta = theta || new Float64Array(TOTAL);
    this.v = this.theta.subarray(OFF_V, OFF_W);
    this.W = []; for (let k = 0; k < HIDDEN; k++) this.W.push(this.theta.subarray(OFF_W + k * INPUT, OFF_W + (k + 1) * INPUT));
    this.b1 = this.theta.subarray(OFF_B1, OFF_W2);
    this.w2 = this.theta.subarray(OFF_W2, OFF_B2);
    this.b2 = this.theta.subarray(OFF_B2, TOTAL);
    if (!theta) {
      const rn = () => (rng() + rng() + rng() + rng() - 2) * 0.6; // 近似正态、方差受控
      for (let k = 0; k < HIDDEN; k++) { for (let i = 0; i < INPUT; i++) this.W[k][i] = rn() * 0.08; this.w2[k] = rn() * 0.04; }
      // 线性残差给规则评分、伤害、击倒、反伤风险一个温和的先验；RL 会在其上学出修正。
      this.v[11] = 0.85; this.v[13] = 0.30; this.v[15] = 0.45; this.v[17] = -0.45; this.v[18] = -0.20; this.v[12] = 0.15;
      this.b2[0] = 0;
    }
  }
  forward(X) { return AGENT.infer({ v: this.v, W: this.W, b1: this.b1, w2: this.w2, b2: this.b2[0] }, X); }
}

const policy = new Policy(mulberry32(1337));
const mAd = new Float64Array(TOTAL), vAd = new Float64Array(TOTAL);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const other = (s) => s === 'player' ? 'foe' : 'player';
const phi = (s) => (s.player.team.reduce((a, p) => a + Math.max(0, p.hp) / p.maxhp, 0) - s.foe.team.reduce((a, p) => a + Math.max(0, p.hp) / p.maxhp, 0)) / 2;

function pickIndex(probs, rng) { let r = rng(), acc = 0; for (let i = 0; i < probs.length; i++) { acc += probs[i]; if (r <= acc) return i; } return probs.length - 1; }

const stats = { episodes: [], trainedEpisodes: EPISODES, seed: 20261222, reward: '势能塑形 = 双方队伍血量差变化；终局胜+1/负-1', algorithm: 'REINFORCE + residual MLP(26-20-1) + entropy + Adam', opponent: 'ArchiveAI 规则修复版（训练时固定）' };
const trainRng = mulberry32(9001);
let baseline = 0, blVar = 1;
const t0 = Date.now();
let recent = [], totalSteps = 0, totalDecisions = 0, totalWins = 0;
let bestTheta = null, bestScore = -Infinity, bestCheckpoint = null;
const setEvalRng = () => { ctx.__evalRng = mulberry32(777); vm.runInContext('Math.random=__evalRng;', ctx); };
const setTrainRng = () => { vm.runInContext('Math.random=__rand;', ctx); };

for (let ep = 1; ep <= EPISODES; ep++) {
  eng.newGame();
  let s = eng.getState();
  let steps = 0, sumR = 0;
  const traj = [];
  while (!s.ended && steps < 160) {
    const forced = !!s.awaitingSwitch;
    const plan = AI.decide(s, 'player') || { ranked: [], score: 0 };
    const acts = AGENT.candidateActions(s, 'player', forced);
    if (!acts.length) break;
    const X = AGENT.makeFeatureMatrix(s, 'player', plan, acts);
    const out = policy.forward(X);
    const chosen = pickIndex(out.probs, trainRng);
    const before = phi(s);
    const a = acts[chosen];
    if (forced) eng.switchPlayer(a.index);
    else if (a.kind === 'move') eng.playMove(a.index);
    else eng.switchPlayer(a.index);
    const after = eng.getState();
    let reward = phi(after) - before;
    if (after.ended) { if (after.winner === 'player') reward += 1; else if (after.winner === 'foe') reward -= 1; }
    traj.push({ X, chosen, out, reward, adv: 0 });
    s = after; steps++; sumR += reward;
  }
  // 折扣回报（不 bootstrap：终局或 160 步截断）
  let G = 0; const gamma = 0.98;
  for (let t = traj.length - 1; t >= 0; t--) { G = traj[t].reward + gamma * G; traj[t].adv = G; }
  const avgG = traj.reduce((a, t) => a + t.adv, 0) / Math.max(1, traj.length);
  baseline = 0.96 * baseline + 0.04 * avgG;
  blVar = 0.98 * blVar + 0.02 * (avgG - baseline) ** 2;
  const std = Math.sqrt(Math.max(0.02, blVar));
  const entCoef = 0.012 * (1 - ep / (EPISODES + 1)) + 0.0008;
  const advNorm = 1 / Math.max(0.4, std);
  // 累积策略梯度（每个 episode 做一次 Adam）
  const g = new Float64Array(TOTAL);
  const gv = g.subarray(OFF_V, OFF_W), gb1 = g.subarray(OFF_B1, OFF_W2), gw2 = g.subarray(OFF_W2, OFF_B2);
  for (const tr of traj) {
    const p = tr.out.probs, hs = tr.out.hidden, adv = clamp((tr.adv - baseline) * advNorm, -4, 4);
    const plen = p.length;
    let H = 0; for (let j = 0; j < plen; j++) H -= p[j] * Math.log(Math.max(1e-12, p[j]));
    const dLog = new Float64Array(plen);
    for (let j = 0; j < plen; j++) dLog[j] = adv * ((j === tr.chosen ? 1 : 0) - p[j]) + entCoef * (-p[j] * (Math.log(Math.max(1e-12, p[j])) + H));
    for (let j = 0; j < plen; j++) {
      const d = dLog[j], x = tr.X[j], h = hs[j];
      for (let i = 0; i < INPUT; i++) gv[i] += d * x[i];
      for (let k = 0; k < HIDDEN; k++) { gw2[k] += d * h[k]; gb1[k] += d * this_w2(policy, k) * (1 - h[k] * h[k]); }
      for (let k = 0; k < HIDDEN; k++) { const dz = d * policy.w2[k] * (1 - h[k] * h[k]), row = policy.W[k]; for (let i = 0; i < INPUT; i++) g[OFF_W + k * INPUT + i] += dz * x[i]; }
    }
  }
  // 小 L2 + Adam ascent
  const n = Math.max(1, traj.length), lr = 0.003 * Math.min(1, ep / 80) * (0.35 + 0.65 * (1 - ep / (EPISODES + 1)));
  for (let q = 0; q < TOTAL; q++) {
    const gq = g[q] / n + (q >= OFF_W ? -0.00002 * policy.theta[q] : 0);
    mAd[q] = 0.9 * mAd[q] + 0.1 * gq; vAd[q] = 0.999 * vAd[q] + 0.001 * gq * gq;
    const mh = mAd[q] / (1 - 0.9 ** ep), vh = vAd[q] / (1 - 0.999 ** ep);
    policy.theta[q] += lr * mh / (Math.sqrt(vh) + 1e-8);
  }
  totalSteps += steps; totalDecisions += traj.length; totalWins += s.winner === 'player' ? 1 : 0;
  recent.push(s.winner === 'player' ? 1 : 0); if (recent.length > 200) recent.shift();
  if (ep % 400 === 0 || ep === 1) {
    const w = recent.reduce((a, b) => a + b, 0) / recent.length;
    console.log(`ep ${ep}/${EPISODES} | winrate(last ${recent.length}) ${(w * 100).toFixed(1)}% | avgSteps ${(totalSteps / ep).toFixed(1)} | baseline ${baseline.toFixed(3)} | ${((Date.now() - t0) / 1000).toFixed(1)}s`);
    stats.episodes.push({ ep, trainWinrate: w, avgSteps: totalSteps / ep, baseline, seconds: (Date.now() - t0) / 1000 });
    if (ep % 400 === 0) {
      setEvalRng();
      const chk = evaluate('rl', 120);
      setTrainRng();
      const score = chk.wins / chk.games + 0.5 * chk.draws / chk.games;
      console.log(`   checkpoint ${ep}: RL greedy vs archive on paired 120 seeds -> W ${chk.wins} L ${chk.losses} D ${chk.draws} cap ${chk.cap}`);
      if (score > bestScore) { bestScore = score; bestTheta = policy.theta.slice(); bestCheckpoint = { episode: ep, winRate: chk.winRate, score, wins: chk.wins, losses: chk.losses, draws: chk.draws, cap: chk.cap }; }
    }
  }
}
function this_w2(pol, k) { return pol.w2[k]; }

// 评估：RL 贪心为玩家，对 ArchiveAI；同时测 ArchiveAI 自对弈作为参照。
function evaluate(mode, games) {
  let wins = 0, losses = 0, draws = 0, cap = 0, steps = 0, switches = 0, moves = 0;
  for (let i = 0; i < games; i++) {
    eng.newGame(); let s = eng.getState(); let st = 0;
    while (!s.ended && st < 200) {
      const forced = !!s.awaitingSwitch;
      if (mode === 'rl' || mode === 'random') {
        let acts = AGENT.candidateActions(s, 'player', forced);
        if (!acts.length) break;
        let chosen;
        if (mode === 'random') chosen = Math.floor(trainRng() * acts.length);
        else { const plan = AI.decide(s, 'player') || { ranked: [], score: 0 }; const X = AGENT.makeFeatureMatrix(s, 'player', plan, acts); const out = policy.forward(X); chosen = out.logits.indexOf(Math.max(...out.logits)); }
        const a = acts[chosen]; if (a.kind === 'switch') switches++; else moves++;
        if (forced) eng.switchPlayer(a.index); else if (a.kind === 'move') eng.playMove(a.index); else eng.switchPlayer(a.index);
      } else { // archive as player
        const plan = AI.decide(s, 'player');
        if (!plan) break;
        let top = plan;
        if (forced) { const cands = plan.ranked.filter((q) => q.kind === 'switch' && q.index !== s.player.active); if (!cands.length) break; top = cands[0]; }
        if (top.kind === 'switch') { switches++; eng.switchPlayer(top.index); }
        else { moves++; eng.playMove(top.moveIndex); }
      }
      s = eng.getState(); st++;
    }
    steps += st;
    if (s.winner === 'player') wins++; else if (s.winner === 'foe') losses++; else if (s.winner === 'draw') draws++; else cap++;
  }
  return { mode, games, wins, losses, draws, cap, winRate: wins / games, nonLossRate: (wins + draws) / games, avgSteps: steps / games, moves, switches };
}
if (bestTheta) { policy.theta.set(bestTheta); setEvalRng(); }
const evalRl = evaluate('rl', EVAL_GAMES), evalArchive = evaluate('archive', EVAL_GAMES), evalRandom = evaluate('random', EVAL_GAMES);
setTrainRng();
console.log('EVAL RL greedy     ', evalRl);
console.log('EVAL Archive self   ', evalArchive);
console.log('EVAL Random         ', evalRandom);
// 说明：cap 表示 200 步评估上限前未分胜负，不计为胜、负或平。
// archivePolicyVsItselfDiagnostic 中规则 AI 作为玩家会与规则对手反复换人，绝大多数局到步数上限，不能当作有意义的强度基线。
stats.eval = { rlGreedy: evalRl, randomPolicy: evalRandom, archivePolicyVsItselfDiagnostic: evalArchive };
stats.evalProtocol = { fixedOpponent: 'ArchiveAI 压缩包规则评分', evaluationGames: EVAL_GAMES, stepCap: 200, 'rlGreedyOpponent': 'ArchiveAI', selectedPolicy: '配对120局checkpoint中 W+0.5D 最高者；单次评估有方差，不代表稳定胜率' };
stats.training = { episodes: EPISODES, totalSteps, totalDecisions, finalTrainWinrate200: recent.reduce((a, b) => a + b, 0) / recent.length, seconds: (Date.now() - t0) / 1000, selectedCheckpoint: bestCheckpoint, checkpointSelectionScore: bestScore };
stats.network = { input: INPUT, hidden: HIDDEN, residualLinear: true };
// 导出浏览器可直接加载的权重（保留 6 位小数，足够推理稳定）。
const r6 = (x) => +Number(x).toFixed(6);
const weights = { input: INPUT, hidden: HIDDEN, v: Array.from(policy.v, r6), W: policy.W.map((row) => Array.from(row, r6)), b1: Array.from(policy.b1, r6), w2: Array.from(policy.w2, r6), b2: r6(policy.b2[0]) };
const out = path.join(SITE, 'assets/showdown/rl-policy.js');
fs.writeFileSync(out, '/* RL policy trained offline: REINFORCE, residual 26-20-1 tanh network, seed 20261222. Generated by rl/train-rl.mjs */\nwindow.RL_POLICY = ' + JSON.stringify(weights) + ';\n', 'utf8');
stats.weightsFile = 'assets/showdown/rl-policy.js'; stats.weightCount = TOTAL;
fs.writeFileSync(path.join(HERE, 'training-report.json'), JSON.stringify(stats, null, 2) + '\n', 'utf8');
fs.writeFileSync(path.join(HERE, 'policy-latest.json'), JSON.stringify(weights) + '\n', 'utf8');
console.log(`saved ${out} (${TOTAL} weights) in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
