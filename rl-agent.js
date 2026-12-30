/*
 * rl-agent.js — 双方共用的 RL 策略特征与推理。
 * 训练脚本与网页使用同一份 makeFeatureMatrix，避免训练/推理特征漂移。
 * 网络结构：线性残差 + 单隐藏层 tanh，输出每个合法行动的 logit。
 * 同一套权重同时用于对手行动和玩家侧推荐；规则评分只提供局面特征与数值解释。
 */
(function (global) {
  'use strict';
  const INPUT = 26, HIDDEN = 20;
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const otherOf = (side) => side === 'player' ? 'foe' : 'player';
  const sumHp = (team) => team.reduce((s, p) => s + Math.max(0, p.hp) / p.maxhp, 0) / 3;
  const alive = (team) => team.filter((p) => p.hp > 0).length;

  function candidateActions(state, side, forced) {
    const me = state[side], out = [];
    if (!forced) {
      const p = me.team[me.active];
      for (let i = 0; i < p.moves.length; i++) out.push({ kind: 'move', index: i, key: 'm' + i });
    }
    for (let i = 0; i < me.team.length; i++) {
      if (i !== me.active && me.team[i].hp > 0) out.push({ kind: 'switch', index: i, key: 's' + i });
    }
    return out;
  }

  /** 返回列主序/行主序均可读的 X：数组长度 = actions.length，每一项是 INPUT 维特征。 */
  function makeFeatureMatrix(state, side, plan, actions) {
    const me = state[side], opp = state[otherOf(side)];
    const p = me.team[me.active], o = opp.team[opp.active];
    const myHp = sumHp(me.team), foeHp = sumHp(opp.team);
    const myAlive = alive(me.team), foeAlive = alive(opp.team);
    const speedShare = p.stats.spe / Math.max(1, p.stats.spe + o.stats.spe);
    const best = plan && typeof plan.score === 'number' ? plan.score : 0;
    const globals = [
      1,
      clamp(p.hp / p.maxhp, 0, 1),
      clamp(o.hp / o.maxhp, 0, 1),
      clamp(myHp - foeHp, -1, 1),
      myAlive / 3,
      foeAlive / 3,
      speedShare,
      clamp((p.boost || 0) / 4, 0, 1),
      clamp((state.turn || 1) / 30, 0, 1),
    ];
    const ranked = plan && plan.ranked ? plan.ranked : [];
    return actions.map((a) => {
      const x = new Array(INPUT).fill(0);
      for (let i = 0; i < globals.length; i++) x[i] = globals[i];
      const r = a.kind === 'switch'
        ? ranked.find((q) => q.kind === 'switch' && q.index === a.index)
        : ranked.find((q) => q.kind === 'move' && q.moveIndex === a.index);
      const rank = r ? ranked.indexOf(r) : -1;
      const score = r && typeof r.score === 'number' ? r.score : -1;
      x[9] = a.kind === 'switch' ? 1 : 0;
      x[10] = r && r.isUtility ? 1 : 0;
      x[11] = clamp(score / 2, -2, 2);
      x[12] = rank === 0 ? 1 : 0;
      x[24] = clamp((score - best) / 2, -2, 1);
      x[25] = a.kind === 'move' ? 1 : 0;
      if (a.kind === 'switch') {
        const t = me.team[a.index];
        const threat = r && typeof r.threatDmg === 'number' ? r.threatDmg : 0;
        const inc = r && typeof r.incomingDmg === 'number' ? r.incomingDmg : 0;
        x[13] = clamp(threat / Math.max(1, o.maxhp), 0, 3);
        x[14] = clamp(threat / Math.max(1, o.hp), 0, 2);
        x[15] = threat >= o.hp ? 1 : 0;
        x[18] = clamp(inc / Math.max(1, t.maxhp), 0, 2);
        x[19] = x[13];
        x[20] = inc < t.hp ? 1 : 0;
        x[23] = clamp(t.hp / t.maxhp, 0, 1);
      } else {
        const m = p.moves[a.index];
        const dmg = r && typeof r.dmg === 'number' ? r.dmg : 0;
        x[13] = clamp(dmg / Math.max(1, o.maxhp), 0, 2);
        x[14] = clamp(dmg / Math.max(1, o.hp), 0, 2);
        x[15] = r && r.willKO ? 1 : 0;
        x[16] = r && r.maybeKO ? 1 : 0;
        x[17] = r && r.iDie ? 1 : 0;
        const riskDmg = r && typeof r.oppBeforeDmg === 'number' ? r.oppBeforeDmg : (plan && typeof plan.oppDmg === 'number' ? plan.oppDmg : 0);
        x[18] = clamp(riskDmg / Math.max(1, p.maxhp), 0, 3);
        x[21] = clamp((r && typeof r.priority === 'number' ? r.priority : (m.priority || 0)) / 2, -1, 1);
        x[22] = clamp((m.power || 0) / 150, 0, 1.2);
        x[23] = clamp(p.hp / p.maxhp, 0, 1);
      }
      return x;
    });
  }

  function softmax(logits) {
    const mx = Math.max(...logits), ex = logits.map((z) => Math.exp(z - mx)), sum = ex.reduce((a, b) => a + b, 0);
    return ex.map((v) => v / sum);
  }

  function infer(weights, X) {
    const { v, W, b1, w2, b2 } = weights;
    const logits = [], hiddens = [];
    for (const x of X) {
      let z = b2 || 0;
      for (let i = 0; i < INPUT; i++) z += v[i] * x[i];
      const h = new Array(HIDDEN);
      for (let k = 0; k < HIDDEN; k++) {
        let u = b1[k];
        const row = W[k];
        for (let i = 0; i < INPUT; i++) u += row[i] * x[i];
        h[k] = Math.tanh(u);
        z += w2[k] * h[k];
      }
      logits.push(z); hiddens.push(h);
    }
    return { logits, hidden: hiddens, probs: softmax(logits) };
  }

  /**
   * 贪心 RL 策略：返回与 ArchiveAI.decide 相同形状的行动对象，便于替换对手 aiPlan。
   * forced=true 时只在存活的后备宝可梦中选。planOverride 可传入已算好的 ArchiveAI 评分项作特征。
   */
  function decide(state, side, weights, forced, planOverride) {
    const actions = candidateActions(state, side, forced);
    if (!actions.length) return null;
    const plan = planOverride || (global.ArchiveAI ? global.ArchiveAI.decide(state, side) : null);
    const X = makeFeatureMatrix(state, side, plan, actions), out = infer(weights, X);
    const ranked = actions.map((a, i) => Object.assign({}, a, { rlLogit: out.logits[i], rlProb: out.probs[i] })).sort((a, b) => b.rlLogit - a.rlLogit);
    const rankedPlans = ranked.map((a) => {
      const me = state[side], opp = state[otherOf(side)], o = opp.team[opp.active];
      const r = plan && plan.ranked ? plan.ranked.find((q) => a.kind === 'switch' ? q.kind === 'switch' && q.index === a.index : q.kind === 'move' && q.moveIndex === a.index) : null;
      const base = a.kind === 'switch' ? Object.assign({ kind: 'switch', index: a.index, target: me.team[a.index], label: me.team[a.index].name, threatDmg: 0, incomingDmg: 0, threat: 0, risk: 0, after: me.team[a.index].hp, bv: 1, freeTurn: 0 }, r || {}) : Object.assign({ kind: 'move', isUtility: false, label: me.team[me.active].moves[a.index].name, dmg: 0 }, r || {});
      return Object.assign(base, { kind: a.kind, rlLogit: a.rlLogit, rlProb: a.rlProb, score: a.rlLogit, model: 'rl' });
    });
    const top = rankedPlans[0];
    // heuristic 保留规则评分对同一局面的诊断（估算伤害、阵亡风险等），只用于解释，不参与选招。
    return Object.assign({}, top, { ranked: rankedPlans, model: 'rl', rlProbs: out.probs, heuristic: plan });
  }

  global.RL_AGENT = { INPUT, HIDDEN, clamp, candidateActions, makeFeatureMatrix, softmax, infer, decide };
})(typeof window !== 'undefined' ? window : globalThis);
