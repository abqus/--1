/*
 * archive-ai.js — 本地 3v3 的对手/建议决策层。
 *
 * 评分口径移植自 PokemonShowdown-Battle/bot/ps-play.js 中已修正的
 * conditionalDmgMul / defenseAbilityMul / calcDamage / decide /
 * strategicValue / smartForcedSwitch；招式数据由同一份 data/moves.js 导出，
 * 放在 archive-moves.js（window.ARCHIVE_MOVES）。本文件不发起任何网络请求。
 *
 * 网页端仍执行简化的回合流程；这里只负责“怎么选”：伤害期望、先后手、
 * KO 与残血价值、对手换人折价、接触反伤、强化/回复效用、换人风险、
 * 倒下后的强制上场。系数保持机器人版本的原值，便于对照复现。
 */
(function (global) {
  'use strict';

  const TYPE_TO_EN = {
    一般: 'Normal', 火: 'Fire', 水: 'Water', 电: 'Electric', 草: 'Grass', 冰: 'Ice',
    格斗: 'Fighting', 毒: 'Poison', 地面: 'Ground', 飞行: 'Flying', 超能力: 'Psychic',
    虫: 'Bug', 岩石: 'Rock', 幽灵: 'Ghost', 龙: 'Dragon', 恶: 'Dark', 钢: 'Steel', 妖精: 'Fairy',
  };
  const TYPE_CHART = {
    地面: { 火: 2, 钢: 2, 毒: 2, 飞行: 0, 水: 0.5, 草: 0.5, 虫: 0.5, 电: 2 },
    龙: { 龙: 2, 钢: 0.5, 妖精: 0 },
    飞行: { 格斗: 2, 虫: 2, 草: 2, 钢: 0.5, 岩: 0.5, 电: 0.5 },
    钢: { 冰: 2, 岩: 2, 妖精: 2, 火: 0.5, 水: 0.5, 电: 0.5, 钢: 0.5 },
    水: { 火: 2, 地面: 2, 岩: 2, 水: 0.5, 草: 0.5, 龙: 0.5 },
    冰: { 龙: 2, 地面: 2, 飞行: 2, 草: 2, 火: 0.5, 水: 0.5, 冰: 0.5, 钢: 0.5 },
    格斗: { 一般: 2, 钢: 2, 冰: 2, 岩: 2, 恶: 2, 飞行: 0.5, 毒: 0.5, 虫: 0.5, 妖精: 0.5 },
    一般: { 岩: 0.5, 钢: 0.5, 幽灵: 0 },
    火: { 草: 2, 冰: 2, 虫: 2, 钢: 2, 火: 0.5, 水: 0.5, 岩: 0.5, 龙: 0.5 },
    恶: { 幽灵: 2, 超能力: 2, 格斗: 0.5, 恶: 0.5, 妖精: 0.5 },
    毒: { 草: 2, 妖精: 2, 毒: 0.5, 地面: 0.5, 岩: 0.5, 幽灵: 0.5, 钢: 0 },
    岩: { 火: 2, 冰: 2, 飞行: 2, 虫: 2, 格斗: 0.5, 地面: 0.5, 钢: 0.5 },
    超能力: { 格斗: 2, 毒: 2, 钢: 0.5, 超能力: 0.5, 恶: 0 },
    草: { 水: 2, 地面: 2, 岩: 2, 火: 0.5, 草: 0.5, 毒: 0.5, 飞行: 0.5, 虫: 0.5, 龙: 0.5, 钢: 0.5 },
    电: { 水: 2, 飞行: 2, 电: 0.5, 草: 0.5, 龙: 0.5, 地面: 0 },
    妖精: { 格斗: 2, 龙: 2, 恶: 2, 火: 0.5, 毒: 0.5, 钢: 0.5 },
  };

  const ITEMS = {
    生命宝珠: { dmg: 1.3, key: 'lifeorb' },
    吃剩的东西: { key: 'leftovers' },
    黑色眼镜: { dark: 1.2, key: 'blackglasses' },
    木炭: { fire: 1.2, key: 'charcoal' },
    驱劲能量: { key: 'boosterenergy' },
  };
  const ABILITY_KEY = {
    粗糙皮肤: 'roughskin', 压迫感: 'pressure', 引水: 'stormdrain',
    古代活性: 'protosynthesis', 大将: 'supremeoverlord',
    猛火: 'blaze', 激流: 'torrent', 茂盛: 'overgrow', 虫之预感: 'swarm',
    技术高手: 'technician', 适应力: 'adaptability', 大力士: 'hugepower',
    多重鳞片: 'multiscale', 过滤: 'filter', 硬壳盔甲: 'solidrock',
    厚脂肪: 'thickfat', 毛茸茸: 'fluffy', 飘浮: 'levitate',
    避雷针: 'lightningrod', 蓄电: 'voltabsorb', 引火: 'flashfire',
    储水: 'waterabsorb', 看门犬: 'guarddog', 铁刺: 'ironbarbs',
    凸凸头盔: 'rockyhelmet',
  };
  const OFFENSIVE = {
    toughclaws: { contact: 1.3 }, strongjaw: { bite: 1.5 }, ironfist: { punch: 1.2 },
    sharpness: { slicing: 1.5 }, megalauncher: { pulse: 1.5 }, reckless: { recoil: 1.2 },
    sheerforce: { sheerforce: 1.3 }, punkrock: { sound: 1.3 },
    steelworker: { type: ['Steel', 1.5] }, transistor: { type: ['Electric', 1.3] },
    rockypayload: { type: ['Rock', 1.5] },
  };
  const OFFENSE_TYPES = {
    multiscale: 'fullHp', shadowshield: 'fullHp', filter: 'superHalve',
    solidrock: 'superHalve', prismarmor: 'superHalve', thickfat: 'fireIce',
    heatproof: 'fire', waterbubble: 'fireAndWater', fluffy: 'fluffy',
    furcoat: 'furcoat', icescales: 'icescales', marvelscale: 'marvelscale',
  };
  const IMMUNITIES = {
    levitate: '地面', eartheater: '地面', waterabsorb: '水', stormdrain: '水',
    dryskin: '水', flashfire: '火', wellbakedbody: '火', voltabsorb: '电',
    lightningrod: '电', motordrive: '电', sapsipper: '草',
  };
  const toID = (s) => String(s || '').toLowerCase().replace(/[^a-z0-9]/g, '');
  const md = (move) => {
    const id = typeof move === 'string' ? toID(move) : toID(move.en || move.id || move.name);
    return global.ARCHIVE_MOVES[id] || null;
  };
  const eff = (typeEn, defTypesCn) => {
    const typeCn = Object.keys(TYPE_TO_EN).find((k) => TYPE_TO_EN[k] === typeEn) || typeEn;
    return defTypesCn.reduce((m, t) => m * ((TYPE_CHART[typeCn] && TYPE_CHART[typeCn][t]) ?? 1), 1);
  };
  const stageMul = (n) => n >= 0 ? (2 + n) / 2 : 2 / (2 - n);
  const itemOf = (mon) => ITEMS[mon.item] || {};
  const abilityKey = (name) => ABILITY_KEY[name] || toID(name);
  const BOOST_ORDER = ['atk', 'def', 'spa', 'spd', 'spe'];
  function bestBoostStat(stats) {
    let top = 'atk';
    for (const k of BOOST_ORDER.slice(1)) if (stats[k] > stats[top]) top = k;
    return top;
  }
  /* 实战里由 entryEffects 写入 protoStat；没有该字段的旧调用方按晴天/携带物推断。 */
  function protoStatFor(mon) {
    if (!mon) return null;
    if (typeof mon.protoStat === 'string') return mon.protoStat;
    if (Object.prototype.hasOwnProperty.call(mon, 'protoStat')) return null;
    if (mon._weather === 'sun' || itemOf(mon).key === 'boosterenergy') return bestBoostStat(mon.stats);
    return null;
  }
  const stageFor = (mon, key) => mon && mon.boosts && typeof mon.boosts[key] === 'number'
    ? mon.boosts[key]
    : key === 'atk' && mon && typeof mon.boost === 'number' ? mon.boost : 0;

  function abilityDamageMul(att, move) {
    const ab = abilityKey(att.ability);
    let m = 1;
    const hpFrac = att.hp / Math.max(1, att.maxhp || att.stats.hp);
    if (ab === 'supremeoverlord') m *= 1 + Math.min(5, att._fainted || 0) * 0.1;
    if (ab === 'blaze' && hpFrac <= 1 / 3 && move.type === 'Fire') m *= 1.5;
    if (ab === 'torrent' && hpFrac <= 1 / 3 && move.type === 'Water') m *= 1.5;
    if (ab === 'overgrow' && hpFrac <= 1 / 3 && move.type === 'Grass') m *= 1.5;
    if (ab === 'swarm' && hpFrac <= 1 / 3 && move.type === 'Bug') m *= 1.5;
    if (ab === 'technician' && move.basePower <= 60) m *= 1.5;
    if (ab === 'adaptability' && att.types.some((t) => TYPE_TO_EN[t] === move.type)) m *= 4 / 3;
    /* 古代活性 / 夸克充能：看触发时选中的最高能力；速度档不参与增伤。 */
    const proto = protoStatFor(att);
    if ((ab === 'protosynthesis' || ab === 'quarkdrive') && proto) {
      const physical = move.category === 'Physical';
      const key = physical ? (toID(move.name) === 'bodypress' ? 'def' : 'atk') : 'spa';
      if (proto === key) m *= 1.3;
    }
    const oa = OFFENSIVE[ab] || {};
    const flags = move.flags || {};
    if (oa.contact && flags.contact) m *= oa.contact;
    if (oa.bite && flags.bite) m *= oa.bite;
    if (oa.punch && flags.punch) m *= oa.punch;
    if (oa.slicing && flags.slicing) m *= oa.slicing;
    if (oa.pulse && flags.pulse) m *= oa.pulse;
    if (oa.sound && flags.sound) m *= oa.sound;
    if (oa.recoil && move.recoil) m *= oa.recoil;
    if (oa.sheerforce && move.secondary) m *= oa.sheerforce;
    if (oa.type && oa.type[0] === move.type) m *= oa.type[1];
    return m;
  }

  /** 单次命中的期望伤害；与压缩包修正后的 calcDamage 同口径（等级按本地 50 级）。 */
  function calcDamage(att, def, move, opts) {
    opts = opts || {};
    const moveData = md(move);
    if (!moveData || !moveData.basePower) return 0;
    const effMul = eff(moveData.type, def.types);
    if (effMul === 0) return 0;
    const defAb = abilityKey(def.ability);
    // 防守特性：免疫优先于任何保底伤害。
    if (IMMUNITIES[defAb] && TYPE_TO_EN[IMMUNITIES[defAb]] === moveData.type) return 0;
    const defType = OFFENSE_TYPES[defAb];
    const physical = moveData.category === 'Physical';
    let defMul = 1;
    if (defType === 'fullHp' && def.hp >= (def.maxhp || def.stats.hp)) defMul *= 0.5;
    if (defType === 'superHalve' && effMul > 1) defMul *= 0.75;
    if (defType === 'fireIce' && (moveData.type === 'Fire' || moveData.type === 'Ice')) defMul *= 0.5;
    if (defType === 'fire' && moveData.type === 'Fire') defMul *= 0.5;
    if (defType === 'fireAndWater' && (moveData.type === 'Fire' || moveData.type === 'Water')) defMul *= 0.5;
    if (defType === 'fluffy' && moveData.type === 'Fire') defMul *= 2;
    if (defType === 'fluffy' && moveData.flags && moveData.flags.contact) defMul *= 0.5;
    if (defType === 'furcoat' && physical) defMul *= 0.5;
    if (defType === 'icescales' && !physical) defMul *= 0.5;
    if (defType === 'marvelscale' && def.status && physical) defMul *= 1 / 1.5;
    if (defAb === 'wonderguard' && effMul <= 1) return 0;

    const mid = toID(moveData.name);
    let atk;
    if (mid === 'bodypress') atk = att.stats.def * stageMul(stageFor(att, 'def'));
    else if (mid === 'foulplay') atk = def.stats.atk * stageMul(stageFor(def, 'atk'));
    else atk = (physical ? att.stats.atk : att.stats.spa) * stageMul(stageFor(att, physical ? 'atk' : 'spa'));
    if (abilityKey(att.ability) === 'hugepower' && physical) atk *= 2;
    const dfn = (physical ? def.stats.def : def.stats.spd) * stageMul(stageFor(def, physical ? 'def' : 'spd'));
    const level = 50;
    const raw = Math.floor(Math.floor(Math.floor(2 * level / 5 + 2) * moveData.basePower * atk / Math.max(1, dfn)) / 50) + 2;
    const stab = att.types.some((t) => TYPE_TO_EN[t] === moveData.type) ? 1.5 : 1;
    const item = itemOf(att);
    let itemMul = item.dmg || 1;
    if (item[moveData.type.toLowerCase()]) itemMul *= item[moveData.type.toLowerCase()];
    const abMul = abilityDamageMul(att, moveData);
    const critChance = moveData.willCrit ? 1 : 1 / 24;
    const critMul = (1 - critChance) + critChance * 1.5;
    let total = raw * effMul * stab * itemMul * abMul * defMul * 0.9 * critMul;
    // 官方多段招式：鳞射 2–5 段，按 3.1 段的平均值折算；其余按单段。
    if (moveData.multihit) total *= 3.1;
    return Math.max(0, Math.floor(total));
  }

  const cloneCtx = (att, fainted, weather) => {
    if (!fainted && !weather) return att;
    return Object.assign({}, att, fainted === undefined ? {} : { _fainted: fainted }, weather ? { _weather: weather } : {});
  };

  function damage(att, def, move, opts) {
    opts = opts || {};
    return calcDamage(cloneCtx(att, opts.attackerFainted || 0, opts.weather || ''), def, move);
  }

  function bestDamageFrom(att, def, opts) {
    let best = 0;
    for (const m of att.moves) {
      const d = damage(att, def, m, opts);
      if (d > best) best = d;
    }
    return best;
  }

  function strategicValue(mon, allMine, oppTypes) {
    const hpFrac = mon.hp / Math.max(1, mon.maxhp);
    let v = 0.5 + 0.5 * hpFrac;
    if (mon.moves.some((m) => { const d = md(m); return d && d.boosts && (d.target === 'self' || d.target === 'adjacentAllyOrSelf'); })) v += 0.25;
    // 本地 50 级能力值约是压缩包 100 级数值的一半，墙线同步减半。
    if (mon.stats && mon.stats.def + mon.stats.spd > 200) v += 0.1;
    if (oppTypes && oppTypes.length) {
      // 取换入者对对手各属性攻击的最差倍率；抵抗（≤0.5）时提高其战略价值。
      let worst = 1;
      for (const t of oppTypes) {
        let m = 1;
        for (const mt of mon.types) m *= (TYPE_CHART[t] && TYPE_CHART[t][mt]) ?? 1;
        worst = Math.min(worst, m);
      }
      if ((worst || 0.25) <= 0.5) v += 0.3;
    }
    return Math.min(1.6, v);
  }

  function effectivePriority(moveData, ability) {
    let p = moveData.priority || 0;
    const ab = abilityKey(ability || '');
    if (ab === 'galewings' && moveData.type === 'Flying' && ability) p += 1;
    if (ab === 'prankster' && moveData.category === 'Status') p += 1;
    if (ab === 'triage' && moveData.flags && moveData.flags.heal) p += 1;
    return p;
  }

  function contactRecoilFraction(moveData, item, ability) {
    if (!moveData.flags || !moveData.flags.contact) return 0;
    let f = 0;
    if (item === '凸凸头盔') f += 1 / 6;
    const ab = abilityKey(ability || '');
    if (ab === 'roughskin' || ab === 'ironbarbs') f += 1 / 8;
    return f;
  }

  function selfDrops(moveData) {
    const out = {};
    if (moveData.self && moveData.self.boosts) for (const k of Object.keys(moveData.self.boosts)) if (moveData.self.boosts[k] < 0) out[k] = moveData.self.boosts[k];
    return Object.keys(out).length ? out : null;
  }

  function stalemateInfo(state, side) {
    const hist = state.history || [];
    const diffs = [];
    for (let i = 1; i < hist.length; i++) {
      const prev = hist[i - 1], cur = hist[i];
      if (prev.playerId !== cur.playerId || prev.foeId !== cur.foeId || !prev.playerMax || !prev.foeMax) continue;
      let dMy = (cur.playerHp - prev.playerHp) / prev.playerMax * 100;
      let dOpp = (cur.foeHp / cur.foeMax - prev.foeHp / prev.foeMax) * 100;
      if (side === 'foe') { const t = dMy; dMy = dOpp; dOpp = t; }
      diffs.push({ id: cur.playerId + '|' + cur.foeId, dMy, dOpp });
    }
    const recent = diffs.slice(-8);
    if (recent.length < 3) return { stalemate: false, advantage: 0 };
    let repeats = 0;
    for (let i = 1; i < recent.length; i++) if (recent[i].id === recent[i - 1].id) repeats++;
    const stalemate = repeats >= recent.length - 2;
    const clamp = (v) => Math.max(-30, Math.min(30, v));
    const myDrift = recent.reduce((s, e) => s + clamp(e.dMy), 0) / recent.length;
    const oppDrift = recent.reduce((s, e) => s + clamp(e.dOpp), 0) / recent.length;
    return { stalemate, advantage: myDrift - oppDrift };
  }

  function opponentFreeTurnValue(oppActive) {
    let v = 0.15;
    let hasSetup = false, hasHazard = false;
    for (const m of oppActive.moves) {
      const d = md(m); if (!d) continue;
      if (d.boosts && d.target === 'self') hasSetup = true;
      if (d.sideCondition) hasHazard = true;
    }
    if (hasSetup) v += 0.2;
    if (hasHazard) v += 0.1;
    v += Math.min(0.25, Math.max(0, oppActive.boost || 0) * 0.05);
    return v;
  }

  function utilityScore(moveData, active, ctx) {
    const deathCost = ctx.oppKO ? (ctx.myValue || 1) : 0;
    const mid = toID(moveData.name);
    if (mid === 'protect' || mid === 'detect') return { score: (ctx.oppKO ? 0.28 : 0.06) - 0.4 * deathCost, tag: 'protect' };
    if (moveData.boosts && (moveData.target === 'self' || moveData.target === 'adjacentAllyOrSelf')) {
      if (!ctx.safe || !ctx.iFaster) return { score: -0.15 - deathCost, tag: 'setup(x)' };
      return { score: 0.45 + 0.15 * (moveData.boosts.atk || moveData.boosts.spa || 0), tag: 'setup' };
    }
    if (moveData.heal && active.hp < active.maxhp * 0.6) {
      return { score: (active.hp / active.maxhp < 0.35 ? 0.5 : 0.25), tag: 'heal' };
    }
    return null;
  }

  function decide(state, side) {
    const other = side === 'player' ? 'foe' : 'player';
    const me = state[side], opp = state[other];
    const active = me.team[me.active], oActive = opp.team[opp.active];
    if (!active || !oActive || active.hp <= 0 || oActive.hp <= 0) return null;
    const myFainted = me.team.filter((m) => m.hp <= 0).length;
    const oppFainted = opp.team.filter((m) => m.hp <= 0).length;
    const myOpts = { attackerFainted: myFainted }, oppOpts = { attackerFainted: oppFainted };
    const mySpeed = active.stats.spe, oppSpeed = oActive.stats.spe;
    // 本地 playMove 的规则：速度相同时我方先动。
    const iFaster = side === 'player' ? mySpeed >= oppSpeed : mySpeed > oppSpeed;
    const oppDmg = bestDamageFrom(oActive, active, oppOpts);
    const oppKO = oppDmg >= active.hp;
    let myBestNow = 0;
    for (const m of active.moves) myBestNow = Math.max(myBestNow, damage(active, oActive, m, myOpts));
    let oppSwitchRisk = 0.2;
    if (myBestNow > 0 && oppDmg < myBestNow * 0.6) oppSwitchRisk = 0.5;
    else if (myBestNow > 0 && oppDmg > myBestNow * 1.4) oppSwitchRisk = 0.1;

    const actsBefore = (moveData, myPriority) => {
      const op = effectivePriority(moveData, oActive.ability);
      if (op !== myPriority) return op > myPriority;
      if (oppSpeed !== mySpeed) return oppSpeed > mySpeed;
      return side === 'foe';
    };
    const beforeCache = new Map();
    const oppDamageActingBefore = (myPriority) => {
      if (beforeCache.has(myPriority)) return beforeCache.get(myPriority);
      let best = 0;
      for (const m of oActive.moves) {
        const d = md(m); if (!d || !d.basePower || !actsBefore(d, myPriority)) continue;
        best = Math.max(best, damage(oActive, active, m, oppOpts));
      }
      beforeCache.set(myPriority, best);
      return best;
    };

    const myValue = strategicValue(active, me.team, oActive.types);
    const st = stalemateInfo(state, side);
    const stalemateLosing = st.stalemate && st.advantage < -1.5;
    const stalemateWinning = st.stalemate && st.advantage > 1.5;
    const lastMove = state.lastMove && state.lastMove[side];
    const options = [];

    active.moves.forEach((move, moveIndex) => {
      const d = md(move); if (!d) return;
      if (d.basePower > 0) {
        let dmgExpected = damage(active, oActive, move, myOpts);
        if (toID(d.name) === 'suckerpunch') {
          let atkCnt = 0, tot = 0;
          for (const om of oActive.moves) { const omd = md(om); if (!omd) continue; tot++; if (omd.basePower > 0) atkCnt++; }
          const pAtk = tot ? atkCnt / tot : 0.7;
          dmgExpected *= Math.max(0.4, 1 - ((1 - pAtk) * 0.6 + oppSwitchRisk * 0.4));
        }
        const willKO = dmgExpected >= oActive.hp;
        const maybeKO = !willKO && dmgExpected >= oActive.hp * 0.7;
        const myPriority = effectivePriority(d, active.ability);
        const prio = myPriority > 0;
        const oppBeforeDmg = oppDamageActingBefore(myPriority);
        const iDie = active.hp > 0 && oppBeforeDmg >= active.hp;
        let gain = dmgExpected / Math.max(1, oActive.maxhp);
        if (willKO) gain += 1.0;
        else if (maybeKO) gain += 0.5;
        if (prio && !iFaster && !iDie) {
          if (willKO && oppKO) gain += 0.5;
          else if (willKO) gain += 0.15;
          else if (oppKO) gain += 0.15;
        }
        gain *= (1 - oppSwitchRisk * 0.5);
        if (stalemateWinning && lastMove === toID(d.name)) gain += 0.2;
        if (stalemateLosing) gain -= 0.05;
        if (iDie) gain = 0;
        let cost = 0;
        if (iDie) cost += myValue;
        const recoil = contactRecoilFraction(d, oActive.item, oActive.ability);
        if (recoil > 0 && !iDie) {
          cost += recoil * myValue;
          if (recoil >= active.hp / Math.max(1, active.maxhp)) cost += myValue;
        }
        const drop = selfDrops(d);
        if (drop && !willKO) {
          const mainStat = d.category === 'Physical' ? 'atk' : 'spa';
          if (drop[mainStat]) cost += 0.25 * (oActive.hp / Math.max(1, oActive.maxhp));
        }
        options.push({ kind: 'move', moveIndex, id: toID(d.name), label: move.name, score: gain - cost,
          dmg: Math.round(dmgExpected), willKO, maybeKO, iDie, oppKO, oppBeforeDmg, priority: myPriority,
          note: drop && !willKO ? 'self-drop' : (recoil > 0 ? 'contact-recoil' : '') });
      } else {
        const myPriority = effectivePriority(d, active.ability);
        const iDie = active.hp > 0 && oppDamageActingBefore(myPriority) >= active.hp;
        const v = utilityScore(d, active, { oppDmg, oppKO, iFaster, safe: !oppKO, myValue, iDie });
        if (!v) return;
        let s = v.score > 0 ? v.score * (1 + oppSwitchRisk * 0.3) : v.score;
        if (stalemateLosing && (v.tag === 'setup' || v.tag === 'status')) s += 0.45;
        if (stalemateWinning && v.tag === 'hazard') s -= 0.15;
        options.push({ kind: 'move', moveIndex, id: toID(d.name), label: move.name + ' (' + v.tag + ')', utilityTag: v.tag, score: s, iDie, priority: myPriority, isUtility: true });
      }
    });

    for (let i = 0; i < me.team.length; i++) {
      if (i === me.active) continue;
      const b = me.team[i]; if (b.hp <= 0) continue;
      const bv = strategicValue(b, me.team, oActive.types);
      const threatDmg = bestDamageFrom(b, oActive, { attackerFainted: myFainted });
      const threat = threatDmg / Math.max(1, oActive.maxhp);
      const incomingDmg = bestDamageFrom(oActive, b, oppOpts);
      const risk = incomingDmg / Math.max(1, b.maxhp) * bv;
      const freeTurn = opponentFreeTurnValue(oActive);
      let score = threat - risk - freeTurn;
      if (bv >= 1.3) score += 0.15;
      if (threatDmg >= oActive.hp) score += 0.35;
      if (stalemateLosing) score += 0.3;
      if (stalemateWinning) score -= 0.25;
      options.push({ kind: 'switch', index: i, target: b, label: b.name, score, threat, risk, threatDmg, incomingDmg, after: b.hp - incomingDmg, bv, freeTurn });
    }

    options.sort((a, b) => b.score - a.score);
    const best = options[0];
    if (!best) return null;
    const bestMove = options.find((o) => o.kind === 'move') || null;
    return Object.assign({}, best, { ranked: options, bestMoveScore: bestMove ? bestMove.score : null,
      riskOfSwitch: oppSwitchRisk, myValue, oppDmg, oppKO, iFaster, priority: best.priority || 0 });
  }

  /** 强制换人：按“换上后的输出 − 对手对它造成的风险×自身价值”排序。 */
  function forcedSwitch(state, side) {
    const other = side === 'player' ? 'foe' : 'player';
    const me = state[side], opp = state[other];
    const oActive = opp.team[opp.active];
    if (!oActive || oActive.hp <= 0) return null;
    const oppFainted = opp.team.filter((m) => m.hp <= 0).length;
    let best = null;
    for (let i = 0; i < me.team.length; i++) {
      if (i === me.active) continue;
      const b = me.team[i]; if (b.hp <= 0) continue;
      const myFainted = me.team.filter((m) => m.hp <= 0).length - (b.hp <= 0 ? 1 : 0);
      const threatDmg = bestDamageFrom(b, oActive, { attackerFainted: myFainted });
      const incomingDmg = bestDamageFrom(oActive, b, { attackerFainted: oppFainted });
      const bv = strategicValue(b, me.team, oActive.types);
      const score = threatDmg / Math.max(1, oActive.maxhp) - incomingDmg / Math.max(1, b.maxhp) * bv;
      const row = { kind: 'switch', index: i, target: b, score, threatDmg, incomingDmg, bv, forced: true };
      if (!best || score > best.score) best = row;
    }
    return best;
  }

  global.ArchiveAI = {
    moves: (global.ARCHIVE_MOVES || {}),
    typeMul: (typeEn, defTypesCn) => eff(typeEn, defTypesCn),
    calcDamage, damage, decide, forcedSwitch, strategicValue, stalemateInfo,
    effectivePriority, contactRecoilFraction,
  };
})(window);
