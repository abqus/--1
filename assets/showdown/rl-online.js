/*
 * rl-online.js — 自动在对局中继续训练双方共用的 RL 策略（浏览器内 REINFORCE + Adam）。
 *
 * 在线学习始终自动开启，没有手动开关：观察 RL 策略实际做出的动作（对手侧总是
 * RL；玩家侧只记录你采纳的最高分推荐）→ 分别从执棋方视角用血量势能差和终局胜负
 * 构造奖励 → 一局结束后把两侧轨迹汇总，做一次小步策略梯度更新并写入 localStorage。
 * 规则评分模式下每局结束也会自动补一局 RL 自练并更新权重。两侧共用同一套权重，
 * 所以一次更新同时改变对手的行动和给你的建议。原始离线策略保留为锚点，可一键重置。
 */
(function (global) {
  'use strict';
  const AGENT = global.RL_AGENT, POLICY = global.RL_POLICY;
  if (!AGENT || !POLICY || !Array.isArray(POLICY.v)) return;

  const KEY = 'ink-battle-online-rl-v1';
  const INPUT = AGENT.INPUT, HIDDEN = POLICY.hidden || AGENT.HIDDEN;
  const GAMMA = 0.98, LR = 0.0012, ENTROPY = 0.008, L2_ANCHOR = 0.001;
  const BETA1 = 0.9, BETA2 = 0.999, ADAM_EPS = 1e-8, MAX_NORM = 5;
  const clamp = AGENT.clamp;

  function cloneWeights(w) {
    return {
      v: w.v.slice(), b2: w.b2,
      w2: w.w2.slice(),
      W: w.W.map((r) => r.slice()),
      b1: w.b1.slice()
    };
  }
  const BASE = cloneWeights(POLICY);

  // 展平成固定顺序的向量，便于 Adam、裁剪和 L2 锚点。
  const OFF = {};
  let TOTAL = 0;
  const seg = (name, n) => { OFF[name] = { o: TOTAL, n }; TOTAL += n; };
  seg('v', INPUT); seg('b2', 1); seg('w2', HIDDEN); seg('W', HIDDEN * INPUT); seg('b1', HIDDEN);

  function toFlat(w) {
    const a = new Float64Array(TOTAL);
    for (let i = 0; i < INPUT; i++) a[OFF.v.o + i] = w.v[i];
    a[OFF.b2.o] = w.b2;
    for (let k = 0; k < HIDDEN; k++) a[OFF.w2.o + k] = w.w2[k];
    for (let k = 0; k < HIDDEN; k++) for (let i = 0; i < INPUT; i++) a[OFF.W.o + k * INPUT + i] = w.W[k][i];
    for (let k = 0; k < HIDDEN; k++) a[OFF.b1.o + k] = w.b1[k];
    return a;
  }
  function fromFlat(a, w) {
    for (let i = 0; i < INPUT; i++) w.v[i] = a[OFF.v.o + i];
    w.b2 = a[OFF.b2.o];
    for (let k = 0; k < HIDDEN; k++) w.w2[k] = a[OFF.w2.o + k];
    for (let k = 0; k < HIDDEN; k++) for (let i = 0; i < INPUT; i++) w.W[k][i] = a[OFF.W.o + k * INPUT + i];
    for (let k = 0; k < HIDDEN; k++) w.b1[k] = a[OFF.b1.o + k];
  }
  const BASE_FLAT = toFlat(BASE);

  let m = new Float64Array(TOTAL), vAdam = new Float64Array(TOTAL), adamT = 0;
  // 固定为 true：旧存档即使写入过 enabled:false，载入后也会自动重新开启学习。
  const enabled = true;
  let pending = null, storageOk = true;
  const stats = { games: 0, wins: 0, losses: 0, draws: 0, updates: 0, baseline: 0, variance: 0.04 };
  const api = { enabled: true, stats, storageOk: true, onChange: null };

  const isNum = (x) => typeof x === 'number' && Number.isFinite(x);
  const arraysOk = (a, len) => Array.isArray(a) && a.length === len && a.every(isNum);
  function validWeights(w) {
    return !!w && arraysOk(w.v, INPUT) && isNum(w.b2) && arraysOk(w.w2, HIDDEN) &&
      arraysOk(w.b1, HIDDEN) && Array.isArray(w.W) && w.W.length === HIDDEN &&
      w.W.every((row) => arraysOk(row, INPUT));
  }

  function load() {
    try {
      const raw = global.localStorage.getItem(KEY);
      if (!raw) return;
      const data = JSON.parse(raw);
      if (!data || data.input !== INPUT || data.hidden !== HIDDEN || !validWeights(data.weights)) return;
      const w = cloneWeights(data.weights);
      for (let i = 0; i < INPUT; i++) POLICY.v[i] = w.v[i];
      POLICY.b2 = w.b2;
      for (let k = 0; k < HIDDEN; k++) { POLICY.w2[k] = w.w2[k]; POLICY.b1[k] = w.b1[k]; }
      for (let k = 0; k < HIDDEN; k++) for (let i = 0; i < INPUT; i++) POLICY.W[k][i] = w.W[k][i];
      if (data.stats) for (const k of ['games', 'wins', 'losses', 'draws', 'updates', 'baseline', 'variance']) if (isNum(data.stats[k])) stats[k] = data.stats[k];
      if (data.adam && data.adam.t > 0 && Array.isArray(data.adam.m) && data.adam.m.length === TOTAL && Array.isArray(data.adam.v) && data.adam.v.length === TOTAL) {
        adamT = data.adam.t;
        for (let q = 0; q < TOTAL; q++) { m[q] = data.adam.m[q]; vAdam[q] = data.adam.v[q]; }
      }
    } catch (e) { storageOk = false; }
  }
  function save() {
    try {
      global.localStorage.setItem(KEY, JSON.stringify({
        input: INPUT, hidden: HIDDEN, weights: cloneWeights(POLICY), enabled: true, stats,
        adam: { t: adamT, m: Array.from(m), v: Array.from(vAdam) }
      }));
      storageOk = true;
    } catch (e) { storageOk = false; }
    api.storageOk = storageOk;
  }
  function notify() { if (typeof api.onChange === 'function') { try { api.onChange(); } catch (e) {} } }

  const teamFraction = (state, side) => state[side].team.reduce((s, p) => s + Math.max(0, p.hp) / p.maxhp, 0) / state[side].team.length;
  // 每个视角都用“己方队伍总血量占比 − 对方队伍总血量占比”作为局面势能。
  const other = (side) => side === 'player' ? 'foe' : 'player';
  const potential = (state, side) => teamFraction(state, side) - teamFraction(state, other(side));
  const freshPending = () => ({ traj: { player: [], foe: [] }, cur: { player: null, foe: null }, before: { player: 0, foe: 0 } });

  function settleSide(state, side) {
    if (!pending || !pending.cur[side]) return;
    let reward = potential(state, side) - pending.before[side];
    if (state.ended) reward += state.winner === side ? 1 : (state.winner === other(side) ? -1 : 0);
    pending.traj[side].push({ X: pending.cur[side].X, chosen: pending.cur[side].chosen, reward });
    pending.cur[side] = null;
    pending.before[side] = 0;
  }

  function settle(state) {
    if (!pending) return;
    settleSide(state, 'player');
    settleSide(state, 'foe');
    if (state.ended) finishEpisode(state);
  }

  function backpropGrad(weights, X, chosen, adv, grad) {
    const out = AGENT.infer(weights, X), probs = out.probs, n = probs.length;
    let H = 0;
    for (let j = 0; j < n; j++) H -= probs[j] * Math.log(probs[j] + 1e-12);
    for (let j = 0; j < n; j++) {
      const p = probs[j], target = j === chosen ? 1 : 0;
      const dLogit = adv * (target - p) + ENTROPY * (-p * (Math.log(p + 1e-12) + H));
      grad[OFF.b2.o] += dLogit;
      const x = X[j], h = out.hidden[j];
      for (let i = 0; i < INPUT; i++) grad[OFF.v.o + i] += dLogit * x[i];
      for (let k = 0; k < HIDDEN; k++) {
        grad[OFF.w2.o + k] += dLogit * h[k];
        const dh = dLogit * weights.w2[k] * (1 - h[k] * h[k]);
        grad[OFF.b1.o + k] += dh;
        const off = OFF.W.o + k * INPUT;
        for (let i = 0; i < INPUT; i++) grad[off + i] += dh * x[i];
      }
    }
  }

  function updateFromTrajectories(groups) {
    // 两个视角各自是一条轨迹；各自计算折扣回报，共享同一套参数与 Adam 状态。
    let n = 0;
    const allReturns = [];
    const sequences = [];
    for (const traj of groups) {
      if (!traj || !traj.length) continue;
      n += traj.length;
      const returns = new Array(traj.length); let G = 0;
      for (let t = traj.length - 1; t >= 0; t--) { G = traj[t].reward + GAMMA * G; returns[t] = G; allReturns.push(G); }
      sequences.push({ traj, returns });
    }
    if (!n) return false;
    const meanG = allReturns.reduce((a, b) => a + b, 0) / n;
    const centered = allReturns.map((g) => g - meanG);
    const varG = centered.reduce((a, b) => a + b * b, 0) / n;
    const firstGame = stats.games === 0;
    const baseline = firstGame ? meanG : stats.baseline;
    const scale = Math.sqrt(Math.max(0.04, firstGame ? varG : stats.variance));
    const grad = new Float64Array(TOTAL);
    for (const seq of sequences) {
      for (let t = 0; t < seq.traj.length; t++) {
        const adv = clamp((seq.returns[t] - baseline) / scale, -4, 4);
        backpropGrad(POLICY, seq.traj[t].X, seq.traj[t].chosen, adv, grad);
      }
    }
    const theta = toFlat(POLICY);
    let norm = 0;
    for (let q = 0; q < TOTAL; q++) {
      grad[q] = grad[q] / n - L2_ANCHOR * (theta[q] - BASE_FLAT[q]);
      norm += grad[q] * grad[q];
    }
    norm = Math.sqrt(norm);
    if (!Number.isFinite(norm)) return false;
    const clip = norm > MAX_NORM ? MAX_NORM / norm : 1;
    const lr = LR / (1 + stats.updates * 0.002);
    adamT++;
    const bc1 = 1 - Math.pow(BETA1, adamT), bc2 = 1 - Math.pow(BETA2, adamT);
    for (let q = 0; q < TOTAL; q++) {
      const g = grad[q] * clip;
      m[q] = BETA1 * m[q] + (1 - BETA1) * g;
      vAdam[q] = BETA2 * vAdam[q] + (1 - BETA2) * g * g;
      theta[q] += lr * (m[q] / bc1) / (Math.sqrt(vAdam[q] / bc2) + ADAM_EPS);
    }
    if (!theta.every(isNum)) return false;
    fromFlat(theta, POLICY);
    const oldBaseline = stats.baseline;
    stats.games++;
    if (firstGame) {
      stats.baseline = meanG;
      stats.variance = Math.max(0.04, varG);
    } else {
      stats.baseline = 0.95 * oldBaseline + 0.05 * meanG;
      stats.variance = 0.98 * stats.variance + 0.02 * Math.pow(meanG - stats.baseline, 2);
    }
    stats.updates++;
    return true;
  }

  function finishEpisode(state) {
    const p = pending; pending = null;
    if (!p) return;
    const groups = [];
    if (p.traj.player.length) groups.push(p.traj.player);
    if (p.traj.foe.length) groups.push(p.traj.foe);
    if (!groups.length) return;
    if (state.winner === 'foe') stats.wins++;
    else if (state.winner === 'player') stats.losses++;
    else stats.draws++;
    updateFromTrajectories(groups);
    save();
    notify();
  }

  /** 记录共用策略实际做出的一手（side 默认 foe，兼容旧调用）；会自动结清该视角上一手的势能奖励。 */
  function recordDecision(state, decision, forced, side) {
    if (!enabled || !decision || !state) return;
    side = side === 'player' ? 'player' : 'foe';
    if (!pending) pending = freshPending();
    settleSide(state, side);
    if (state.ended) return;
    const acts = AGENT.candidateActions(state, side, !!forced);
    const chosen = decision.kind === 'switch'
      ? acts.findIndex((a) => a.kind === 'switch' && a.index === decision.index)
      : acts.findIndex((a) => a.kind === 'move' && a.index === (typeof decision.moveIndex === 'number' ? decision.moveIndex : decision.index));
    if (chosen < 0) return;
    const plan = global.ArchiveAI ? global.ArchiveAI.decide(state, side) : null;
    const X = AGENT.makeFeatureMatrix(state, side, plan, acts);
    pending.before[side] = potential(state, side);
    pending.cur[side] = { X, chosen };
  }

  function abort() { pending = null; }
  /** 保留旧 API 名称，但学习是自动常开的：任何关闭请求都无效。 */
  function setEnabled() {
    api.enabled = true;
    return true;
  }
  function reset() {
    pending = null;
    for (let i = 0; i < INPUT; i++) POLICY.v[i] = BASE.v[i];
    POLICY.b2 = BASE.b2;
    for (let k = 0; k < HIDDEN; k++) { POLICY.w2[k] = BASE.w2[k]; POLICY.b1[k] = BASE.b1[k]; }
    for (let k = 0; k < HIDDEN; k++) for (let i = 0; i < INPUT; i++) POLICY.W[k][i] = BASE.W[k][i];
    m = new Float64Array(TOTAL); vAdam = new Float64Array(TOTAL); adamT = 0;
    for (const k of Object.keys(stats)) stats[k] = 0;
    stats.variance = 0.04;
    save(); notify();
  }

  load();
  api.enabled = enabled; api.storageOk = storageOk;
  api.recordDecision = recordDecision; api.settle = settle; api.abort = abort;
  api.sides = ['player', 'foe'];
  api.setEnabled = setEnabled; api.reset = reset;
  global.RL_ONLINE = api;
})(typeof window !== 'undefined' ? window : globalThis);
