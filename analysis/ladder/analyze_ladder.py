"""Reward ladder O00 -> O01 -> P01 -> P02 -> P03 -> P04: complementarity of experts trained on nested rewards.

Input   raw_dir: per-host compact Hard records (collect_remote.py), all hosts AMD (bit-identical evaluation)
        r00_dir: eval_perturb.py outputs of the original R00 experts (j=0 = Hard), for the P04 reproduction check
Pair families (same domain + structure):
  S   same level, different seed      L  same seed, different level      LS  different level and seed
  A   same level + seed, different structure (reference only)
L / LS split by level classes: OO (O00-O01), OP (outcome-only x process), PPadj (adjacent process levels), PPfar.
Gain G0 = Hard union SR - max single SR (percentage points). CIs: case bootstrap (B) and resampling of pairs.
Regression (primary inference): G0 ~ S_outcome dummy + (L|LS x class) dummies + SRmax + SR gap + SRlo(1-SRhi) + pn_residual,
  base = S pairs of process levels.
Env: MIN_SR (default 0.10) drops failed experts; NULL=<reps> runs a synthetic-null calibration of the regression instead.
Usage: python analyze_ladder.py <raw_dir> <r00_dir> <out_prefix>
"""
import glob, itertools, json, os, re, sys
import numpy as np

RAWD, R00D, PREF = sys.argv[1:4]
LV = ['O00', 'O01', 'P01', 'P02', 'P03', 'P04']; IDX = {l: i for i, l in enumerate(LV)}
DOMS = ('3d', 'aero'); STS = ('direct', 'pn_residual'); FAILS = ['caught', 'oob', 'crash', 'timeout']
CLS = ['OO', 'OP', 'PPadj', 'PPfar']
CLN = {'OO': '无过程–无过程（O00–O01）', 'OP': '无过程–有过程', 'PPadj': '有过程相邻级', 'PPfar': '有过程隔级'}
pat = re.compile(r'^(3d|aero)_([OP]\d\d)_(direct|pn_residual)_s(\d)$')
B = int(os.environ.get('B', '1000')); rng = np.random.default_rng(20261221)
MIN_SR = float(os.environ.get('MIN_SR', '0.10'))


def ci(a): return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def boot_w(n):
    idx = rng.integers(0, n, size=(B, n)); w = np.zeros((B, n))
    np.add.at(w, (np.repeat(np.arange(B), n), idx.ravel()), 1.0)
    return np.vstack([np.full((1, n), 1.0 / n), w / n])


def lclass(a, b):
    oa, ob = a.startswith('O'), b.startswith('O')
    if oa and ob: return 'OO'
    if oa or ob: return 'OP'
    return 'PPadj' if abs(IDX[a] - IDX[b]) == 1 else 'PPfar'


def family(k1, k2):
    d1, l1, s1, z1 = k1; d2, l2, s2, z2 = k2
    if d1 != d2: return None
    if s1 == s2:
        if l1 == l2 and z1 != z2: return 'S'
        if l1 != l2 and z1 == z2: return 'L'
        if l1 != l2 and z1 != z2: return 'LS'
    elif l1 == l2 and z1 == z2: return 'A'
    return None


def analyze(X, dom, boot=True):
    keys = sorted(k for k in X if k[0] == dom); n = len(next(iter(X.values())))
    W = boot_w(n) if boot else np.full((1, n), 1.0 / n)
    pairs, U, A0, B0 = [], [], [], []
    for k1, k2 in itertools.combinations(keys, 2):
        f = family(k1, k2)
        if not f: continue
        pairs.append((k1, k2, f, lclass(k1[1], k2[1]) if f in ('L', 'LS') else None))
        U.append(X[k1] | X[k2]); A0.append(X[k1]); B0.append(X[k2])
    U, A0, B0 = (W @ np.array(v, float).T for v in (U, A0, B0))
    G = 100 * (U - np.maximum(A0, B0))
    sr = {k: float(X[k].mean()) for k in keys}
    out = dict(n_experts=len(keys), families={}, regression={}, matched=[])
    groups = {}
    for p, (k1, k2, f, c) in enumerate(pairs):
        groups.setdefault(f, []).append(p); groups.setdefault(f'{f}:{k1[2]}', []).append(p)
        if c: groups.setdefault(f'{f}:{c}', []).append(p); groups.setdefault(f'{f}:{c}:{k1[2]}', []).append(p)
    if boot:
        for g, idx in groups.items():
            m = G[:, idx].mean(1)
            phi = [np.corrcoef(X[pairs[p][0]], X[pairs[p][1]])[0, 1] for p in idx
                   if X[pairs[p][0]].std() > 0 and X[pairs[p][1]].std() > 0]
            out['families'][g] = dict(n=len(idx), G0=float(m[0]), ci=ci(m[1:]), phi=float(np.mean(phi)) if phi else None)
        for f in ('L', 'LS', 'A'):
            for suf in ('', ':direct', ':pn_residual'):
                if f + suf in groups and 'S' + suf in groups:
                    a, s = groups[f + suf], groups['S' + suf]; d = G[:, a].mean(1) - G[:, s].mean(1)
                    pc = [rng.choice(G[0, a], len(a)).mean() - rng.choice(G[0, s], len(s)).mean() for _ in range(B)]
                    out['families'][f'{f}-S{suf}'] = dict(mean=float(d[0]), ci=ci(d[1:]), pair_ci=ci(pc))
        # matched excess per level pair within a structure: mean L (LS) gain - mean S gain of the two levels
        for st in STS:
            for a, b in itertools.combinations(LV, 2):
                sel = lambda f, cond: [p for p, (k1, k2, ff, _) in enumerate(pairs) if ff == f and k1[2] == st and cond(k1[1], k2[1])]
                Li = sel('L', lambda x, y: {x, y} == {a, b}); LSi = sel('LS', lambda x, y: {x, y} == {a, b})
                Si = sel('S', lambda x, y: x in (a, b))
                if not Li or not Si: continue
                srl = lambda l: [100 * sr[k] for k in keys if k[1] == l and k[2] == st]
                row = dict(st=st, a=a, b=b, cls=lclass(a, b), sr_a=float(np.mean(srl(a))), sr_b=float(np.mean(srl(b))),
                           nL=len(Li), nS=len(Si), L=float(G[0, Li].mean()), S=float(G[0, Si].mean()))
                eL = G[:, Li].mean(1) - G[:, Si].mean(1); row['eL'] = float(eL[0]); row['eL_ci'] = ci(eL[1:])
                if LSi:
                    eLS = G[:, LSi].mean(1) - G[:, Si].mean(1); row['eLS'] = float(eLS[0]); row['eLS_ci'] = ci(eLS[1:])
                out['matched'].append(row)
    # regression on S, L, LS pairs
    rows = [p for p in range(len(pairs)) if pairs[p][2] in ('S', 'L', 'LS')]
    so = any(pairs[p][2] == 'S' and pairs[p][0][1][0] == 'O' for p in rows)   # outcome-only seed pairs get their own dummy
    dums = [(f, c) for f in ('L', 'LS') for c in CLS if any(pairs[p][2] == f and pairs[p][3] == c for p in rows)]
    def zrow(k1, k2, f, c):
        hi, lo = max(sr[k1], sr[k2]), min(sr[k1], sr[k2])
        return [1.0] + ([1.0 * (f == 'S' and k1[1][0] == 'O')] if so else []) + [1.0 * (f == ff and c == cc) for ff, cc in dums] + [100 * hi, 100 * (hi - lo), 100 * lo * (1 - hi)] + \
               ([1.0 * (k1[2] == 'pn_residual')] if len({k[2] for k in keys}) > 1 else [])
    Z = np.array([zrow(*pairs[p]) for p in rows]); y = G[0, rows]
    names = ['常数'] + (['S 无过程级换种子'] if so else []) + [f'{f} {CLN[c]}' for f, c in dums] + ['较好者成功率', '成功率差', '独立基准 SRlo·(1−SRhi)'] + \
            (['pn_residual'] if Z.shape[1] > 4 + len(dums) + so else [])
    bhat = np.linalg.lstsq(Z, y, rcond=None)[0]
    bb = np.array([np.linalg.lstsq(Z[i], y[i], rcond=None)[0] for i in (rng.integers(0, len(y), len(y)) for _ in range(B))])
    out['regression'] = {nm: dict(coef=float(bhat[j]), ci=ci(bb[:, j])) for j, nm in enumerate(names)}
    out['sr'] = {'_'.join(map(str, k)): v for k, v in sr.items()}
    return out


# ---------------------------------------------------------------- load
raw, host_of, cpu_of = {}, {}, {}
for f in sorted(glob.glob(os.path.join(RAWD, '*.json'))):
    h = os.path.basename(f)[:-5]; d = json.load(open(f)); cpu_of[h] = d['cpu']
    for e, r in d['eval'].items():
        m = pat.match(e)
        if m: k = (m[1], m[2], m[3], int(m[4])); raw[k] = r; host_of[k] = h
X_all = {k: np.array([c == '1' for c in r['v']]) for k, r in raw.items()}
X = {k: v for k, v in X_all.items() if v.mean() >= MIN_SR}; EXCL = sorted(set(X_all) - set(X))
print('experts', len(X_all), 'used', len(X), 'excluded', len(EXCL), file=sys.stderr)

if os.environ.get('NULL'):
    # synthetic null: shared case difficulty + independent expert noise, SR matched to the real experts, no family effect
    reps = int(os.environ['NULL']); cover = {}; coefs = {}
    from statistics import NormalDist
    nd = NormalDist()
    for r in range(reps):
        Xn = {}
        for dom in DOMS:
            dc = rng.standard_normal(1000)
            for k in [k for k in X if k[0] == dom]:
                eps = rng.standard_normal(1000); a = nd.inv_cdf(min(max(X[k].mean(), 1e-3), 1 - 1e-3)) * np.sqrt(2)
                Xn[k] = (a + dc + eps) > 0
        for dom in DOMS:
            o = analyze(Xn, dom, boot=False)
            for nm, v in o['regression'].items():
                if nm.startswith('L') or nm.startswith('S '):
                    cover.setdefault((dom, nm), []).append(v['ci'][0] <= 0 <= v['ci'][1]); coefs.setdefault((dom, nm), []).append(v['coef'])
    for (dom, nm), v in sorted(cover.items()):
        print(f'{dom} | {nm} | 覆盖 0 的比例 {np.mean(v):.2f} | 系数均值 {np.mean(coefs[(dom, nm)]):+.3f} | 系数标准差 {np.std(coefs[(dom, nm)]):.3f}')
    sys.exit(0)

res = dict(min_sr=MIN_SR, excluded=['_'.join(map(str, k)) for k in EXCL], domains={}, profile={}, repro={})
# ---------------------------------------------------------------- P04 vs original R00 (same seed)
for f in sorted(glob.glob(os.path.join(R00D, '*_R00_*.json'))):
    m = re.match(r'^(3d|aero)_R00_(direct|pn_residual)_s(\d)$', os.path.basename(f)[:-5]); k = (m[1], 'P04', m[2], int(m[3]))
    v = json.load(open(f))['vectors']['0']; v = np.array([c == '1' for c in v])
    if k in X_all:
        res['repro']['_'.join(map(str, k))] = dict(host=host_of[k], sr_ladder=float(X_all[k].mean()), sr_r00=float(v.mean()),
                                                    flips=int((X_all[k] != v).sum()))
# ---------------------------------------------------------------- descriptive per level
for k, r in sorted(raw.items()):
    fl = r['flag']; stp = [s for s, x in zip(r['steps'], r['v']) if x == '1']
    val = [int(v['successes']) for v in r.get('val', []) if v.get('successes') not in (None, '')]
    res['profile']['_'.join(map(str, k))] = dict(sr=100 * float(X_all[k].mean()), **{m: 100 * sum(x == m for x in fl) / len(fl) for m in ['goal'] + FAILS},
        steps=float(np.mean(stp)) if stp else None, val_best=max(val) if val else None, sel=r.get('sel'))
for dom in DOMS:
    res['domains'][dom] = analyze(X, dom)
json.dump(res, open(PREF + '.json', 'w'), ensure_ascii=False, indent=1)

# ---------------------------------------------------------------- report
f2 = lambda v: f'{v:+.2f}'; cis = lambda c: f'[{c[0]:+.2f}, {c[1]:+.2f}]'
P = res['profile']
L = ['# 奖励阶梯互补性（自动生成表）', '',
     f'已评测专家 {len(X_all)} 个（共 72 个）。互补性只用 Hard 成功率 ≥ {100 * MIN_SR:.0f}% 的 {len(X)} 个；剔除 {len(EXCL)} 个：' +
     ('、'.join('_'.join(map(str, k)) for k in EXCL) or '无') + '。', '增益单位为百分点；G0 = Hard 并集成功率 − 较好者成功率。', '',
     '## 1 单专家 Hard 成功率（%，种子 0/1/2；— 表示还没出）', '', '| 级别 | ' + ' | '.join(f'{d} {s}' for d in DOMS for s in STS) + ' |',
     '|---|' + '---|' * 4]
for lv in LV:
    cells = []
    for d in DOMS:
        for s in STS:
            v = [P.get(f'{d}_{lv}_{s}_{z}') for z in range(3)]; got = [x['sr'] for x in v if x]
            cells.append(('/'.join('—' if x is None else f"{x['sr']:.1f}" for x in v)) + (f'（均 {np.mean(got):.1f}）' if got else ''))
    L.append(f'| {lv} | ' + ' | '.join(cells) + ' |')
L += ['', '## 2 Easy 验证最好成功数（/256，种子 0/1/2）', '', '| 级别 | ' + ' | '.join(f'{d} {s}' for d in DOMS for s in STS) + ' |', '|---|' + '---|' * 4]
for lv in LV:
    L.append(f'| {lv} | ' + ' | '.join('/'.join('—' if not P.get(f'{d}_{lv}_{s}_{z}') or P[f'{d}_{lv}_{s}_{z}']['val_best'] is None
                                                else str(P[f'{d}_{lv}_{s}_{z}']['val_best']) for z in range(3)) for d in DOMS for s in STS) + ' |')
L += ['', '## 3 结局分布（Hard，%，已出种子平均）', '', '| 域 | 结构 | 级别 | 到达 | 被捕 | 越界 | 坠地 | 超时 | 成功平均步数 |', '|---|---|---|---:|---:|---:|---:|---:|---:|']
for d in DOMS:
    for s in STS:
        for lv in LV:
            v = [P[f'{d}_{lv}_{s}_{z}'] for z in range(3) if f'{d}_{lv}_{s}_{z}' in P]
            if not v: continue
            st = [x['steps'] for x in v if x['steps']]
            L.append(f"| {d} | {s} | {lv} | " + ' | '.join(f"{np.mean([x[m] for x in v]):.1f}" for m in ['goal'] + FAILS) +
                     f" | {np.mean(st):.0f} |" if st else f"| {d} | {s} | {lv} | " + ' | '.join(f"{np.mean([x[m] for x in v]):.1f}" for m in ['goal'] + FAILS) + ' | — |')
L += ['', '## 4 P04 与原 R00 专家（同种子）的 Hard 向量', '', '| 专家 | 训练机 | 阶梯 SR | 原 R00 SR | 翻转案例 |', '|---|---|---:|---:|---:|']
for k, v in res['repro'].items():
    L.append(f"| {k} | {v['host']} | {100 * v['sr_ladder']:.1f} | {100 * v['sr_r00']:.1f} | {v['flips']} |")
for dom in DOMS:
    o = res['domains'][dom]; F = o['families']
    L += ['', f'## 5 {dom}：配对族增益', '', '| 族 | 对数 | φ | G0 | 案例 95%CI |', '|---|---:|---:|---:|---|']
    order = ['S', 'L'] + [f'L:{c}' for c in CLS] + ['LS'] + [f'LS:{c}' for c in CLS] + ['A']
    for st in ('', ':direct', ':pn_residual'):
        for g in order:
            gg = g + st if g in ('S', 'L', 'LS', 'A') else (g + st if st else g)
            if gg in F:
                r = F[gg]; L.append(f"| {gg} | {r['n']} | {'—' if r['phi'] is None else format(r['phi'], '.3f')} | {f2(r['G0'])} | {cis(r['ci'])} |")
    L += ['', '| 差值 | G0 | 案例 CI | 配对重抽样 CI |', '|---|---:|---|---|']
    for g in ('L-S', 'LS-S', 'A-S', 'L-S:direct', 'LS-S:direct', 'L-S:pn_residual', 'LS-S:pn_residual'):
        if g in F: L.append(f"| {g} | {f2(F[g]['mean'])} | {cis(F[g]['ci'])} | {cis(F[g]['pair_ci'])} |")
    L += ['', f'## 6 {dom}：回归（基准 = 有过程级换种子的 S 对；配对重抽样 CI）', '', '| 变量 | G0 系数 | 95%CI |', '|---|---:|---|']
    for nm, v in o['regression'].items():
        L.append(f"| {nm} | {v['coef']:+.3f} | {cis(v['ci'])} |")
    L += ['', f'## 7 {dom}：按级别对的匹配超额（L 或 LS 对增益 − 两级各自种子对增益平均）', '',
          '| 结构 | a | b | 类 | SR a | SR b | L 对数 | S 对数 | L 增益 | S 增益 | 超额 L−S | 案例 CI | 超额 LS−S | 案例 CI |', '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|']
    for r in o['matched']:
        L.append(f"| {r['st']} | {r['a']} | {r['b']} | {CLN[r['cls']]} | {r['sr_a']:.1f} | {r['sr_b']:.1f} | {r['nL']} | {r['nS']} | {f2(r['L'])} | {f2(r['S'])} | "
                 f"{f2(r['eL'])} | {cis(r['eL_ci'])} | " + (f"{f2(r['eLS'])} | {cis(r['eLS_ci'])} |" if 'eLS' in r else '— | — |'))
open(PREF + '.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
