"""Experiment 2: complementarity of strategy-different reward profiles (PPOP experts).

Inputs
  out_dir   eval_perturb.py outputs of all experts, evaluated on ONE AMD host (j=0 is the Hard evaluation)
  raw_dir   per-host Hard records gathered from the training hosts (collect_exp2_remote.py):
            used for the cross-host consistency check and for behaviour (termination reason, steps)
  phase1    optional: eval_perturb.py outputs of the phase-1 R00-R09 PPO pool (seeds 1-2), as reference
Pair families (same domain):
  S  same profile + structure, different seed        R  same structure + seed, different profile
  RS same structure, different profile and seed       A  same profile + seed, different structure
  R/RS split by profile tier: anchor-single, single-single, cross (anchor/single x strategy), strategy-strategy
Gains (percentage points): G0 = Hard union - max SR; Gm / Gs = micro-perturbation union gain / cross-fitted
structural gain (see analysis/perturbation/analyze_perturb.py). Matched excess for a profile pair (a, b) in one
structure: mean gain of its R (or RS) pairs - mean gain of the S pairs of a and of b.
CIs: case bootstrap (B=1000) and resampling of profile pairs (or pairs) within a group.
Usage: python analyze_exp2.py <out_dir> <raw_dir> <profiles.json> <out_prefix> [phase1_dir]
"""
import glob, itertools, json, os, re, sys
import numpy as np

OUTD, RAWD, PROF, PREF = sys.argv[1:5]; P1 = sys.argv[5] if len(sys.argv) > 5 else None
NAME = {k: v['name'] for k, v in json.load(open(PROF, encoding='utf-8')).items()}
TIER = {'P01': 'anchor', 'P03': 'single', 'P09': 'single', 'P13': 'single', 'P23': 'single', 'P24': 'single',
        'P18': 'strategy', 'P19': 'strategy', 'P21': 'strategy', 'P22': 'strategy'}
SUBS = ['anchor-single', 'single-single', 'cross', 'strategy-strategy']
SUBN = {'anchor-single': '锚点–单项', 'single-single': '单项–单项', 'cross': '跨档（锚点/单项–策略）',
        'strategy-strategy': '策略–策略', 'weight': '小幅改权重（第1阶段 R01–R09）'}
pat = re.compile(r'^(3d|aero)_([RP]\d\d)_(direct|pn_residual)_s(\d)$')
MICRO = [0, 1, 2, 3, 4]
B = 1000; rng = np.random.default_rng(20261221)
DOMS = ('3d', 'aero'); STS = ('direct', 'pn_residual')
FAILS = ['caught', 'oob', 'crash', 'timeout']


def load(d, keep):
    X = {}
    for f in sorted(glob.glob(os.path.join(d, '*.json'))):
        m = pat.match(os.path.basename(f)[:-5])
        if not m or not keep(m[2]): continue
        o = json.load(open(f))
        X[(m[1], m[2], m[3], int(m[4]))] = np.array([[c == '1' for c in o['vectors'][str(j)]] for j in range(9)])
    return X


def boot_w(n):
    idx = rng.integers(0, n, size=(B, n)); w = np.zeros((B, n))
    np.add.at(w, (np.repeat(np.arange(B), n), idx.ravel()), 1.0)
    return np.vstack([np.full((1, n), 1.0 / n), w / n])          # row 0 = point estimate


def pair_arrays(A, Bv, draws):
    a = A[draws].astype(float); b = Bv[draws].astype(float)
    u = (A[draws] | Bv[draws]).mean(0); xa, xb = a.mean(0), b.mean(0)
    k = len(draws); s = np.zeros(a.shape[1]); tie_a = xa.mean() >= xb.mean()
    for i in range(k):
        rest = [t for t in range(k) if t != i]
        pa, pb = a[rest].mean(0), b[rest].mean(0)
        s += np.where((pa > pb) | ((pa == pb) & tie_a), a[i], b[i])
    return u, xa, xb, s / k


def family(k1, k2):
    d1, p1, s1, z1 = k1; d2, p2, s2, z2 = k2
    if d1 != d2: return None
    if s1 == s2:
        if p1 == p2 and z1 != z2: return 'S'
        if p1 != p2 and z1 == z2: return 'R'
        if p1 != p2 and z1 != z2: return 'RS'
    elif p1 == p2 and z1 == z2: return 'A'
    return None


def sub_of(p1, p2, tierf):
    t = tuple(sorted((tierf(p1), tierf(p2))))
    return {('anchor', 'single'): 'anchor-single', ('single', 'single'): 'single-single',
            ('strategy', 'strategy'): 'strategy-strategy', ('anchor', 'strategy'): 'cross',
            ('single', 'strategy'): 'cross', ('weight', 'weight'): 'weight'}[t]


def ci(a): return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def resample_ci(v):
    v = np.asarray(v); bs = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1); return ci(bs)


def analyze(X, dom, tierf):
    keys = sorted(k for k in X if k[0] == dom); n = X[keys[0]].shape[1]; W = boot_w(n)
    pairs, cols = [], {c: [] for c in ('u0', 'a0', 'b0', 'um', 'xa', 'xb', 's')}
    for k1, k2 in itertools.combinations(keys, 2):
        f = family(k1, k2)
        if not f: continue
        A, Bv = X[k1], X[k2]
        sub = sub_of(k1[1], k2[1], tierf) if f in ('R', 'RS') else None
        pairs.append((k1, k2, f, sub))
        u, xa, xb, s = pair_arrays(A, Bv, MICRO)
        for c, v in zip(cols, (A[0] | Bv[0], A[0], Bv[0], u, xa, xb, s)): cols[c].append(v)
    M = {c: W @ np.array(v, float).T for c, v in cols.items()}
    G = dict(G0=100 * (M['u0'] - np.maximum(M['a0'], M['b0'])), Gm=100 * (M['um'] - np.maximum(M['xa'], M['xb'])),
             Gs=100 * (M['s'] - np.maximum(M['xa'], M['xb'])))
    sr = {k: float(X[k][0].mean()) for k in keys}
    out = dict(n_experts=len(keys), families={}, matched=[], tiers={})
    # family means
    groups = {}
    for p, (k1, k2, f, sub) in enumerate(pairs):
        groups.setdefault(f, []).append(p)
        if sub: groups.setdefault(f'{f}:{sub}', []).append(p)
    for g, idx in groups.items():
        r = dict(n=len(idx))
        for q, v in G.items():
            m = v[:, idx].mean(1); r[q] = float(m[0]); r[q + '_ci'] = ci(m[1:])
        a0 = np.array([X[pairs[p][0]][0] for p in idx]); b0 = np.array([X[pairs[p][1]][0] for p in idx])
        r['phi'] = float(np.nanmean([np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan for x, y in zip(a0, b0)]))
        out['families'][g] = r
    for f in ('R', 'RS', 'A'):
        if f in groups and 'S' in groups:
            for q, v in G.items():
                d = v[:, groups[f]].mean(1) - v[:, groups['S']].mean(1)
                pt = [v[0, groups[f]], v[0, groups['S']]]
                pc = [rng.choice(pt[0], len(pt[0])).mean() - rng.choice(pt[1], len(pt[1])).mean() for _ in range(B)]
                out['families'][f'{f}-S_{q}'] = dict(mean=float(d[0]), ci=ci(d[1:]), pair_ci=ci(pc))
    # matched excess per profile pair
    profs = sorted({k[1] for k in keys}); sts = sorted({k[2] for k in keys})
    for st in sts:
        for a, b in itertools.combinations(profs, 2):
            sel = lambda f, cond: [p for p, (k1, k2, ff, _) in enumerate(pairs) if ff == f and k1[2] == st and cond(k1[1], k2[1])]
            Ri = sel('R', lambda x, y: {x, y} == {a, b}); RSi = sel('RS', lambda x, y: {x, y} == {a, b})
            Si = sel('S', lambda x, y: x in (a, b))
            if not Ri or not Si: continue
            row = dict(st=st, a=a, b=b, sub=sub_of(a, b, tierf),
                       sr_a=float(np.mean([sr[k] for k in keys if k[1] == a and k[2] == st])),
                       sr_b=float(np.mean([sr[k] for k in keys if k[1] == b and k[2] == st])))
            for q, v in G.items():
                row[f'R_{q}'] = v[:, Ri].mean(1); row[f'S_{q}'] = v[:, Si].mean(1)
                row[f'eR_{q}'] = row[f'R_{q}'] - row[f'S_{q}']
                if RSi: row[f'eRS_{q}'] = v[:, RSi].mean(1) - row[f'S_{q}']
            out['matched'].append(row)
    for sub in sorted({r['sub'] for r in out['matched']}) + ['all']:
        rows = [r for r in out['matched'] if sub == 'all' or r['sub'] == sub]
        t = dict(n=len(rows))
        for q in G:
            for e in ('R', 'S', 'eR', 'eRS'):
                k = f'{e}_{q}'
                if k not in rows[0]: continue
                m = np.mean([r[k] for r in rows], axis=0)
                t[k] = float(m[0]); t[k + '_ci'] = ci(m[1:])
                if e.startswith('e'): t[k + '_pair_ci'] = resample_ci([r[k][0] for r in rows])
        out['tiers'][sub] = t
    # leave-one-seed-out jackknife of the matched excess (training-randomness uncertainty; needs >= 3 seeds)
    seeds = sorted({k[3] for k in keys})
    def tier_points(zs):
        acc = {}
        for st in sts:
            for a, b in itertools.combinations(profs, 2):
                sel = lambda f, cond: [p for p, (k1, k2, ff, _) in enumerate(pairs) if ff == f and k1[2] == st and
                                       k1[3] in zs and k2[3] in zs and cond(k1[1], k2[1])]
                Ri = sel('R', lambda x, y: {x, y} == {a, b}); RSi = sel('RS', lambda x, y: {x, y} == {a, b})
                Si = sel('S', lambda x, y: x in (a, b))
                if not Ri or not Si or not RSi: continue
                v = {f'e{f}_{q}': G[q][0, I].mean() - G[q][0, Si].mean() for q in G for f, I in (('R', Ri), ('RS', RSi))}
                for g in (sub_of(a, b, tierf), 'all'): acc.setdefault(g, []).append(v)
        return {g: {k: float(np.mean([x[k] for x in rows])) for k in rows[0]} for g, rows in acc.items()}
    if len(seeds) >= 3:
        jk = [tier_points(set(seeds) - {z}) for z in seeds]; nj = len(jk)
        for g, t in out['tiers'].items():
            for k in jk[0].get(g, {}):
                if not all(g in j and k in j[g] for j in jk): continue
                th = np.array([j[g][k] for j in jk])
                t[k + '_jk_se'] = float(np.sqrt((nj - 1) / nj * ((th - th.mean()) ** 2).sum()))
    # regression on S and R pairs (point gains): G ~ subfamily dummies + SRmax + |gap| + structure
    rows = [(p, pairs[p]) for p in range(len(pairs)) if pairs[p][2] in ('S', 'R', 'RS')]
    dums = [(f, s) for f in ('R', 'RS') for s in SUBS + ['weight'] if any(pp[2] == f and pp[3] == s for _, pp in rows)]
    def gind(k1, k2):
        hi, lo = max(sr[k1], sr[k2]), min(sr[k1], sr[k2]); return 100 * lo * (1 - hi)
    Z = np.array([[1.0] + [1.0 * (pp[2] == f and pp[3] == s) for f, s in dums] +
                  [100 * max(sr[pp[0]], sr[pp[1]]), 100 * abs(sr[pp[0]] - sr[pp[1]]), gind(pp[0], pp[1]),
                   1.0 * (pp[0][2] == 'pn_residual')] for _, pp in rows])
    names = ['常数'] + [f'{f} {SUBN[s]}' for f, s in dums] + ['较好者成功率', '成功率差', '独立基准 SRlo·(1−SRhi)', 'pn_residual']
    reg = {}
    for q in ('G0', 'Gs'):
        y = np.array([G[q][0, p] for p, _ in rows])
        bhat = np.linalg.lstsq(Z, y, rcond=None)[0]
        bb = []
        for _ in range(B):
            i = rng.integers(0, len(y), len(y)); bb.append(np.linalg.lstsq(Z[i], y[i], rcond=None)[0])
        bb = np.array(bb)
        reg[q] = {nm: dict(coef=float(bhat[j]), ci=ci(bb[:, j])) for j, nm in enumerate(names)}
    out['regression'] = reg
    out['sr'] = {'_'.join(map(str, k)): v for k, v in sr.items()}; out['_W'] = W
    return out


def pools(X, dom, W):
    """k=3 pools: S3 = one profile x 3 seeds; R3 = 3 profiles x 1 seed; RS3 = 3 profiles x 3 different seeds."""
    keys = sorted(k for k in X if k[0] == dom); E = {k: W @ X[k][0].astype(float) for k in keys}
    def gain(mem):
        u = W @ np.logical_or.reduce([X[k][0] for k in mem]).astype(float)
        return 100 * (u - np.max([E[k] for k in mem], axis=0))
    profs = sorted({k[1] for k in keys}); seeds = sorted({k[3] for k in keys}); res = {}
    if len(seeds) < 3: return None
    have = set(keys)
    for st in sorted({k[2] for k in keys}):
        S3 = {p: gain([(dom, p, st, z) for z in seeds]) for p in profs if all((dom, p, st, z) in have for z in seeds)}
        for T in itertools.combinations(profs, 3):
            if not all(p in S3 for p in T): continue
            r3 = np.mean([gain([(dom, p, st, z) for p in T]) for z in seeds], axis=0)
            rs3 = np.mean([gain([(dom, p, st, z) for p, z in zip(T, perm)]) for perm in itertools.permutations(seeds)], axis=0)
            s3 = np.mean([S3[p] for p in T], axis=0)
            nstrat = sum(TIER[p] == 'strategy' for p in T)
            res.setdefault(nstrat, []).append((s3, r3, rs3)); res.setdefault('all', []).append((s3, r3, rs3))
    out = {}
    for g, v in res.items():
        s3, r3, rs3 = (np.mean([x[i] for x in v], axis=0) for i in range(3))
        out[str(g)] = dict(n=len(v), S3=float(s3[0]), R3=float(r3[0]), RS3=float(rs3[0]),
                           R3_S3=float(r3[0] - s3[0]), R3_S3_ci=ci((r3 - s3)[1:]),
                           RS3_S3=float(rs3[0] - s3[0]), RS3_S3_ci=ci((rs3 - s3)[1:]),
                           RS3_S3_pair_ci=resample_ci([x[2][0] - x[0][0] for x in v]))
    return out


def spearman(x, y):
    def rk(v):
        v = np.asarray(v, float); o = np.argsort(v); r = np.empty(len(v)); r[o] = np.arange(len(v))
        for u in np.unique(v): r[v == u] = r[v == u].mean()
        return r
    return float(np.corrcoef(rk(x), rk(y))[0, 1])


# ---------------------------------------------------------------- load
X_all = load(OUTD, lambda p: p in TIER)
MIN_SR = float(os.environ.get('MIN_SR', '0.10'))   # experts below this Hard SR count as failed training
X = {k: v for k, v in X_all.items() if v[0].mean() >= MIN_SR}; EXCL = sorted(set(X_all) - set(X))
print('experts', len(X_all), 'used', len(X), 'excluded', len(EXCL))
raw, host_of, cpu_of = {}, {}, {}
for f in sorted(glob.glob(os.path.join(RAWD, '*.json'))):
    h = os.path.basename(f)[:-5]; d = json.load(open(f)); cpu_of[h] = d['cpu']
    for e, r in d['eval'].items():
        m = pat.match(e); k = (m[1], m[2], m[3], int(m[4])); raw[k] = r; host_of[k] = h

res = dict(consistency={}, domains={}, pools={}, phase1={}, behaviour={})
# ---------------------------------------------------------------- cross-host consistency
for h in sorted(cpu_of):
    ks = [k for k in X_all if host_of.get(k) == h]
    fl = [int(np.sum(X_all[k][0] != np.array([c == '1' for c in raw[k]['v']]))) for k in ks]
    res['consistency'][h] = dict(cpu=cpu_of[h], n=len(ks), identical=sum(x == 0 for x in fl),
                                 mean_flips=float(np.mean(fl)) if fl else None, max_flips=max(fl) if fl else None)
# ---------------------------------------------------------------- main analysis
for dom in DOMS:
    o = analyze(X, dom, lambda p: TIER[p]); W = o.pop('_W')
    res['pools'][dom] = pools(X, dom, W)
    # behaviour: failure-mode distribution (host records), TV distance per profile pair vs matched excess
    def fm(k):
        fl = raw[k]['flag']; c = np.array([sum(x == m for x in fl) for m in FAILS], float); return c / max(c.sum(), 1)
    tv, ex, gap = [], [], []
    for r in o['matched']:
        z = [np.abs(fm((dom, r['a'], r['st'], s)) - fm((dom, r['b'], r['st'], s))).sum() / 2 for s in (0, 1, 2)
             if (dom, r['a'], r['st'], s) in raw and (dom, r['b'], r['st'], s) in raw]
        r['tv_fail'] = float(np.mean(z)); tv.append(r['tv_fail']); ex.append(r['eR_Gs'][0]); gap.append(abs(r['sr_a'] - r['sr_b']))
    res['behaviour'][dom] = dict(spearman_excessGs_tv=spearman(ex, tv), spearman_excessGs_srgap=spearman(ex, gap),
                                 spearman_tv_srgap=spearman(tv, gap), n=len(ex))
    o['matched'] = [{k: (float(v[0]) if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in o['matched']]
    res['domains'][dom] = o
# per-profile descriptive table
desc = {}
for k in X_all:
    d, p, st, z = k; r = raw[k]; fl = r['flag']; stp = [s for s, v in zip(r['steps'], r['v']) if v == '1']
    desc.setdefault((d, p, st), []).append(dict(sr=100 * X_all[k][0].mean(), sr_micro=100 * X_all[k][MICRO].mean(),
        **{m: 100 * sum(x == m for x in fl) / len(fl) for m in ['goal'] + FAILS}, steps=float(np.mean(stp)) if stp else np.nan))
res['profiles'] = {f'{d}|{p}|{st}': {m: (float(np.nanmean(z)) if (z := [x[m] for x in v if not (m == 'steps' and np.isnan(x[m]))]) else np.nan) for m in v[0]} | dict(sr_seeds=[x['sr'] for x in v])
                   for (d, p, st), v in sorted(desc.items())}
# ---------------------------------------------------------------- phase-1 reference (same definitions)
if P1:
    X1 = {k: v for k, v in load(P1, lambda p: p.startswith('R') and p != 'R05').items() if v[0].mean() >= MIN_SR}
    for dom in DOMS:
        if sum(k[0] == dom for k in X1) < 2: continue
        o1 = analyze(X1, dom, lambda p: 'weight'); o1.pop('_W'); o1.pop('matched'); o1.pop('sr')
        res['phase1'][dom] = o1

# ---------------------------------------------------------------- report
f2 = lambda v: f'{v:+.2f}'; cis = lambda c: f'[{c[0]:+.2f}, {c[1]:+.2f}]'
jks = lambda t, k: (f"[{t[k] - 1.96 * t[k + '_jk_se']:+.2f}, {t[k] + 1.96 * t[k + '_jk_se']:+.2f}]" if k + '_jk_se' in t else '—')
L = ['# 实验 2：策略差异奖励的互补性（自动生成表）', '',
     f'专家 {len(X_all)} 个（10 个 profile × 2 域 × 2 结构 × 种子 0/1/2），全部在同一台 AMD 机器上评测；j=0 为 Hard 1000 案例/域。',
     f'互补性分析只用 Hard 成功率 ≥ {100 * MIN_SR:.0f}% 的专家（{len(X)} 个）；剔除 {len(EXCL)} 个：' + ('、'.join(f"{d}_{p}_{s}_s{z}" for d, p, s, z in EXCL) or '无') + '。',
     '增益单位为百分点。G0 = Hard 并集增益；Gm = 微扰（j=0–4）并集增益；Gs = 微扰下交叉拟合的结构性增益。', '',
     '## 1 跨机评测一致性（训练机自带评测 vs 统一评测）', '', '| 训练机 | CPU | 专家数 | 逐位相同 | 平均翻转案例 | 最大翻转 |', '|---|---|---:|---:|---:|---:|']
for h, c in res['consistency'].items():
    L.append(f"| {h} | {c['cpu']} | {c['n']} | {c['identical']} | {c['mean_flips']:.1f} | {c['max_flips']} |")
L += ['', '## 2 单个专家成功率（Hard，3 个种子平均；括号内为各种子）', '',
      '| profile | 名称 | 档位 | 3d direct | 3d pn_residual | aero direct | aero pn_residual |', '|---|---|---|---|---|---|---|']
for p in sorted(TIER, key=lambda p: (['anchor', 'single', 'strategy'].index(TIER[p]), p)):
    cells = []
    for d in DOMS:
        for st in STS:
            q = res['profiles'].get(f'{d}|{p}|{st}')
            cells.append(f"{q['sr']:.1f} ({'/'.join(f'{x:.0f}' for x in q['sr_seeds'])})" if q else '—')
    L.append(f"| {p} | {NAME[p]} | {dict(anchor='锚点', single='单项', strategy='策略')[TIER[p]]} | " + ' | '.join(cells) + ' |')
L += ['', '## 3 结局分布与成功步数（Hard，训练机评测记录，种子平均，%）', '',
      '| 域 | profile | 结构 | 到达 | 被捕 | 越界 | 坠地 | 超时 | 成功平均步数（有成功的种子平均） |', '|---|---|---|---:|---:|---:|---:|---:|---:|']
for key, q in res['profiles'].items():
    d, p, st = key.split('|')
    L.append(f"| {d} | {p} | {st} | {q['goal']:.1f} | {q['caught']:.1f} | {q['oob']:.1f} | {q['crash']:.1f} | {q['timeout']:.1f} | {'—' if np.isnan(q['steps']) else f"{q['steps']:.0f}"} |")
for dom in DOMS:
    o = res['domains'][dom]
    L += ['', f'## 4 {dom}：配对族增益', '', '| 族 | 对数 | φ | G0 | G0 95%CI | Gm | Gs | Gs 95%CI |', '|---|---:|---:|---:|---|---:|---:|---|']
    for g in ['S', 'R'] + [f'R:{s}' for s in SUBS] + ['RS'] + [f'RS:{s}' for s in SUBS] + ['A']:
        if g in o['families']:
            r = o['families'][g]; nm = g if ':' not in g else g.split(':')[0] + ' ' + SUBN[g.split(':')[1]]
            L.append(f"| {nm} | {r['n']} | {r['phi']:.3f} | {f2(r['G0'])} | {cis(r['G0_ci'])} | {f2(r['Gm'])} | {f2(r['Gs'])} | {cis(r['Gs_ci'])} |")
    L.append('')
    for f in ('R', 'RS', 'A'):
        for q in ('G0', 'Gs'):
            kk = f'{f}-S_{q}'
            if kk in o['families']:
                r = o['families'][kk]; L.append(f"- {f}−S（{q}）：{f2(r['mean'])}；案例重抽样 {cis(r['ci'])}；配对重抽样 {cis(r['pair_ci'])}")
    L += ['', f'## 5 {dom}：按 profile 对匹配的超额互补（R 或 RS 对增益 − 两个 profile 各自种子对增益的平均）', '',
          '| 组 | profile 对数 | R 增益 Gs | S 增益 Gs | 超额 R−S（G0） | 案例 CI | 超额 R−S（Gs） | 案例 CI | profile 对重抽样 CI | 种子刀切 ±1.96SE | 超额 RS−S（Gs） | 案例 CI | profile 对重抽样 CI | 种子刀切 ±1.96SE |',
          '|---|---:|---:|---:|---:|---|---:|---|---|---|---:|---|---|---|']
    for sub in SUBS + ['all']:
        if sub not in o['tiers']: continue
        t = o['tiers'][sub]
        L.append(f"| {SUBN.get(sub, '全部')} | {t['n']} | {f2(t['R_Gs'])} | {f2(t['S_Gs'])} | {f2(t['eR_G0'])} | {cis(t['eR_G0_ci'])} | {f2(t['eR_Gs'])} | {cis(t['eR_Gs_ci'])} | {cis(t['eR_Gs_pair_ci'])} | {jks(t, 'eR_Gs')} | {f2(t['eRS_Gs'])} | {cis(t['eRS_Gs_ci'])} | {cis(t['eRS_Gs_pair_ci'])} | {jks(t, 'eRS_Gs')} |")
    if dom in res['phase1']:
        t = res['phase1'][dom]['tiers']['all']
        L.append(f"| {SUBN['weight']}（种子 1/2） | {t['n']} | {f2(t['R_Gs'])} | {f2(t['S_Gs'])} | {f2(t['eR_G0'])} | {cis(t['eR_G0_ci'])} | {f2(t['eR_Gs'])} | {cis(t['eR_Gs_ci'])} | {cis(t['eR_Gs_pair_ci'])} | — | {f2(t['eRS_Gs'])} | {cis(t['eRS_Gs_ci'])} | {cis(t['eRS_Gs_pair_ci'])} | — |")
    L += ['', f'## 6 {dom}：回归（S、R、RS 配对；基准 = S 族；控制成功率；配对重抽样 CI）', '', '| 变量 | G0 系数 | 95%CI | Gs 系数 | 95%CI |', '|---|---:|---|---:|---|']
    for nm in o['regression']['G0']:
        a, b = o['regression']['G0'][nm], o['regression']['Gs'][nm]
        L.append(f"| {nm} | {a['coef']:+.3f} | {cis(a['ci'])} | {b['coef']:+.3f} | {cis(b['ci'])} |")
    bh = res['behaviour'][dom]
    L += ['', f"- 行为距离（失败结局分布的总变差距离，同种子平均）与超额 R−S（Gs）的 Spearman：{bh['spearman_excessGs_tv']:+.2f}；"
          f"超额与成功率差：{bh['spearman_excessGs_srgap']:+.2f}；行为距离与成功率差：{bh['spearman_tv_srgap']:+.2f}（n={bh['n']}）"]
    pl = res['pools'][dom]
    L += ['', f'## 7 {dom}：三专家池的并集增益（G0；S3=1 个 profile×3 种子，R3=3 个 profile×同一种子，RS3=3 个 profile×3 个不同种子）', '',
          '| 池中策略档 profile 数 | 组合数 | S3 | R3 | RS3 | R3−S3 | 案例 CI | RS3−S3 | 案例 CI | 组合重抽样 CI |', '|---|---:|---:|---:|---:|---:|---|---:|---|---|']
    for g in ['0', '1', '2', '3', 'all']:
        if g in pl:
            r = pl[g]
            L.append(f"| {g if g != 'all' else '全部'} | {r['n']} | {f2(r['S3'])} | {f2(r['R3'])} | {f2(r['RS3'])} | {f2(r['R3_S3'])} | {cis(r['R3_S3_ci'])} | {f2(r['RS3_S3'])} | {cis(r['RS3_S3_ci'])} | {cis(r['RS3_S3_pair_ci'])} |")
L += ['', '## 8 各 profile 对的匹配超额（Gs，按 3 个种子平均）', '', '| 域 | 结构 | a | b | 组 | SR a | SR b | 失败分布距离 | R 增益 | S 增益 | 超额 R−S | 超额 RS−S |', '|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
for dom in DOMS:
    for r in sorted(res['domains'][dom]['matched'], key=lambda r: -r['eR_Gs']):
        L.append(f"| {dom} | {r['st']} | {r['a']} | {r['b']} | {SUBN[r['sub']]} | {100 * r['sr_a']:.1f} | {100 * r['sr_b']:.1f} | {r['tv_fail']:.2f} | {f2(r['R_Gs'])} | {f2(r['S_Gs'])} | {f2(r['eR_Gs'])} | {f2(r.get('eRS_Gs', np.nan))} |")
open(PREF + '.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
json.dump(res, open(PREF + '.json', 'w'), indent=1, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else float(v))
print('\n'.join(L[:200]))
