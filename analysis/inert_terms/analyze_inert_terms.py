"""Inert reward terms and effective reward difference vs Hard complementarity.

Inputs (all existing, no training):
  raw/<host>.json  per-run term statistics from reward_components.jsonl (gathered per host)
  raw/<host>.npz   late-training (last 20%) per-episode weighted term contributions
  ../eval_vectors/*.json  Hard 1000-case success vectors
  reward catalog (reward_candidates.json from the pool code package)

Per same-seed reward pair (i, j) (PPO, same domain/structure/seed):
  d_nom  = sum_k |log(w_i[k] / w_j[k])|                              nominal weight distance
  d_eff  = std(G_i - G_j) / std((G_i + G_j)/2) on both runs' own late episodes,
           G_r = sum_terms w_r * raw_term  (raw = logged contribution / own weight)
  d_rank = 1 - Spearman(G_i, G_j)
  d_beh  = Euclidean distance of standardized behaviour signatures
           (late mean raw term per episode + outcome fractions)
Hard: gain = P(i or j) - max SR, phi = per-case correlation.
Usage: python analyze_inert_terms.py <catalog.json>
"""
import glob, itertools, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAT = json.load(open(sys.argv[1], encoding='utf-8'))
rng = np.random.default_rng(0)

# ---------- reward weights ----------
W = {}
for dom, dd in CAT['domains'].items():
    key = '3d' if dom.startswith('3d') and 'aero' not in dom else 'aero'
    for r in dd['rewards']:
        W[(key, r['id'])] = r['reward_weights']
FIXED = {'full_input_quadratic'}


def wkey(label):
    return re.sub(r'_p[12]$', '', label)


# ---------- logs ----------
stats, mats, labels = {}, {}, None
for f in sorted(glob.glob(os.path.join(HERE, 'raw', '*.json'))):
    t = open(f, encoding='utf-8').read().strip()
    if not t:
        continue
    d = json.loads(t); labels = d['labels']; stats.update(d['stats'])
    z = f[:-5] + '.npz'
    if os.path.exists(z) and os.path.getsize(z) > 0:
        with np.load(z) as Z:
            for k in Z.files:
                mats[k] = Z[k]
L = labels; LI = {l: i for i, l in enumerate(L)}
pat = re.compile(r'^(PPO|SAC|TD3)/(3d|aero)_(R\d\d)_(direct|pn_residual)_s(\d)$')

# ---------- Hard vectors ----------
X = {}
for f in glob.glob(os.path.join(HERE, '..', 'eval_vectors', '*.json')):
    for k, v in json.load(open(f, encoding='utf-8')).items():
        X[k] = np.array([c == '1' for c in v['v']])

out = {'notes': []}
lines = ['# 惰性奖励项与有效奖励差异', '']

# ---------- A. term activity ----------
lines += ['## A. 奖励项激活情况（全部带日志的训练，后 20% 回合）', '',
          '| 奖励项 | PPO 激活回合比例（均值） | SAC/TD3 激活回合比例（最大） | PPO R00 中每回合贡献绝对值占比（3D / Aero） |',
          '|---|---:|---:|---:|']
share = {}
for dom in ['3d', 'aero']:
    rows = [np.abs(np.array(stats[k]['late_mean'])) for k in stats
            if k.startswith('PPO/') and pat.match(k) and pat.match(k)[2] == dom and pat.match(k)[3] == 'R00']
    m = np.mean(rows, 0); share[dom] = m / m.sum()
for i, l in enumerate(L):
    ppo = np.mean([stats[k]['present_frac'][i] for k in stats if k.startswith('PPO/')])
    off = np.max([stats[k]['present_frac'][i] for k in stats if not k.startswith('PPO/')])
    lines.append(f'| {l} | {ppo:.3f} | {off:.3f} | {share["3d"][i]*100:.2f}% / {share["aero"][i]*100:.2f}% |')
dead = [l for i, l in enumerate(L) if max(s['present_frac'][i] for s in stats.values()) == 0]
lines += ['', f'在全部 {len(stats)} 个训练（PPO/SAC/TD3）中从未触发的项：' + '、'.join(dead), '']
out['dead_terms_all_runs'] = dead; out['n_runs_logged'] = len(stats)


# ---------- per-run returns under any reward ----------
def returns(C, dom, own, others):
    """C: n x L weighted contributions under reward `own`; return dict rid -> G (n,)"""
    wo = W[(dom, own)]
    raw = np.zeros_like(C, dtype=float)
    for l, i in LI.items():
        if l in FIXED or wkey(l) not in wo:
            raw[:, i] = C[:, i]; continue
        w = wo[wkey(l)]
        raw[:, i] = C[:, i] / w if w != 0 else 0.0
    G = {}
    for r in others:
        wr = W[(dom, r)]; g = np.zeros(len(C))
        for l, i in LI.items():
            if l in FIXED or wkey(l) not in wr:
                g += raw[:, i]
            else:
                g += wr[wkey(l)] * raw[:, i]
        G[r] = g
    return G, raw


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def nominal(dom, a, b):
    wa, wb = W[(dom, a)], W[(dom, b)]
    s = 0.0
    for k in set(wa) | set(wb):
        x, y = wa.get(k, 0.0), wb.get(k, 0.0)
        if x > 0 and y > 0:
            s += abs(np.log(x / y))
        elif x != y:
            s += 1.0
    return s


# behaviour signature: late mean raw per term (non-terminal, non-dead) + outcome fractions
SIG_TERMS = [l for l in L if l not in dead and not l.startswith('R_') and l not in ('goal_time_w', 'timeout_dist_w')]
runs = {}
for k in stats:
    m = pat.match(k)
    if not m or m[1] != 'PPO' or (k + '|late') not in mats:
        continue
    alg, dom, rid, st, sd = m[1], m[2], m[3], m[4], int(m[5])
    C = mats[k + '|late'].astype(float)
    G, raw = returns(C, dom, rid, [rid])
    sig = [raw[:, LI[l]].mean() for l in SIG_TERMS]
    for o in ['R_GOAL', 'R_CAUGHT', 'R_OOB', 'R_CRASH', 'R_TIMEOUT']:
        sig.append(float((C[:, LI[o]] != 0).mean()))
    runs[(dom, rid, st, sd)] = dict(C=C, sig=np.array(sig))
missing = sorted(k for k in stats if k.startswith('PPO/') and (k + '|late') not in mats)
out['ppo_runs_with_matrices'] = len(runs); out['ppo_runs_missing_matrices'] = missing

# standardize signatures within (domain, structure)
for dom in ['3d', 'aero']:
    for st in ['direct', 'pn_residual']:
        ks = [k for k in runs if k[0] == dom and k[2] == st]
        if not ks:
            continue
        S = np.array([runs[k]['sig'] for k in ks]); mu, sdv = S.mean(0), S.std(0) + 1e-9
        for k in ks:
            runs[k]['z'] = (runs[k]['sig'] - mu) / sdv


def hard(dom, rid, st, sd):
    return X.get(f'PPO/{dom}_{rid}_{st}_s{sd}')


def pairstat(a, b):
    sa, sb = a.mean(), b.mean(); u = (a | b).mean()
    phi = float(np.corrcoef(a, b)[0, 1]) if 0 < sa < 1 and 0 < sb < 1 else np.nan
    return dict(gain=100 * (u - max(sa, sb)), phi=phi, mx=100 * max(sa, sb), gap=100 * abs(sa - sb), eq=float((a == b).mean()))


# ---------- B. reward pairs ----------
R, S = [], []
for (k1, k2) in itertools.combinations(sorted(runs), 2):
    d1, r1, s1, z1 = k1; d2, r2, s2, z2 = k2
    if d1 != d2 or s1 != s2:
        continue
    h1, h2 = hard(*k1), hard(*k2)
    if h1 is None or h2 is None:
        continue
    ps = pairstat(h1, h2)
    dbeh = float(np.linalg.norm(runs[k1]['z'] - runs[k2]['z']))
    if r1 != r2 and z1 == z2:
        Ga, _ = returns(runs[k1]['C'], d1, r1, [r1, r2]); Gb, _ = returns(runs[k2]['C'], d1, r2, [r1, r2])
        gi = np.concatenate([Ga[r1], Gb[r1]]); gj = np.concatenate([Ga[r2], Gb[r2]])
        deff = float(np.std(gi - gj) / (np.std((gi + gj) / 2) + 1e-9))
        drank = 1 - spearman(gi, gj)
        R.append(dict(ps, dom=d1, st=s1, seed=z1, a=r1, b=r2, d_nom=nominal(d1, r1, r2), d_eff=deff, d_rank=drank, d_beh=dbeh))
    elif r1 == r2 and z1 != z2:
        S.append(dict(ps, dom=d1, st=s1, a=r1, seeds=[z1, z2], d_beh=dbeh))
out['reward_pairs'] = R; out['seed_pairs'] = S

# effective change of each reward relative to R00 (mean over groups)
lines += ['## B. 每个奖励相对 R00 的名义差异与有效差异', '',
          '| 场景 | 奖励 | 改动 | 名义距离 | 有效距离 d_eff（均值） | 1−秩相关 | 与同种子 R00 的 Hard 逐例一致率 |', '|---|---|---|---:|---:|---:|---:|']
per_r = {}
for p in R:
    if 'R00' in (p['a'], p['b']):
        o = p['b'] if p['a'] == 'R00' else p['a']
        per_r.setdefault((p['dom'], o), []).append(p)
for (dom, o), ps in sorted(per_r.items()):
    ov = next(r['overrides'] for dd in CAT['domains'].values() for r in dd['rewards'] if r['id'] == o)
    lines.append(f"| {dom} | {o} | {json.dumps(ov, ensure_ascii=False)} | {np.mean([p['d_nom'] for p in ps]):.2f} | "
                 f"{np.mean([p['d_eff'] for p in ps]):.4f} | {np.mean([p['d_rank'] for p in ps]):.4f} | {np.mean([p['eq'] for p in ps])*100:.1f}% |")
lines.append('')


# ---------- C. correlations ----------
def ols_coef(y, cols):
    A = np.column_stack([np.ones(len(y))] + cols)
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return beta


def perm_test(rows, xkey, ykey, n=2000):
    """Spearman(x, y) with labels permuted within (dom, st, seed) groups (Mantel-style)."""
    x = np.array([r[xkey] for r in rows]); y = np.array([r[ykey] for r in rows])
    ok = ~np.isnan(x) & ~np.isnan(y); obs = spearman(x[ok], y[ok])
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r['dom'], r['st'], r['seed']), []).append(i)
    cnt = 0
    for _ in range(n):
        yp = y.copy()
        for g, ids in groups.items():
            names = sorted({rows[i]['a'] for i in ids} | {rows[i]['b'] for i in ids})
            perm = dict(zip(names, rng.permutation(names)))
            look = {(rows[i]['a'], rows[i]['b']): y[i] for i in ids}
            look.update({(b, a): v for (a, b), v in list(look.items())})
            for i in ids:
                yp[i] = look.get((perm[rows[i]['a']], perm[rows[i]['b']]), np.nan)
        okp = ok & ~np.isnan(yp)
        if abs(spearman(x[okp], yp[okp])) >= abs(obs):
            cnt += 1
    return obs, (cnt + 1) / (n + 1)


lines += ['## C. 名义差异 / 有效差异 / 行为差异 与 Hard 互补的关系（同种子奖励对，PPO）', '',
          '组内标签置换检验（Mantel 式，2000 次）。正的 Spearman 表示差异越大，该指标越大。', '',
          '| 场景 | 对数 | x | y | Spearman | 置换 p |', '|---|---:|---|---|---:|---:|']
corr = {}
for dom in ['3d', 'aero']:
    rows = [r for r in R if r['dom'] == dom]
    for xk, yk in [('d_nom', 'gain'), ('d_eff', 'gain'), ('d_rank', 'gain'), ('d_beh', 'gain'),
                   ('d_nom', 'phi'), ('d_eff', 'phi'), ('d_beh', 'phi'), ('d_eff', 'd_beh'), ('d_nom', 'd_beh')]:
        rho, p = perm_test(rows, xk, yk)
        corr[f'{dom}|{xk}|{yk}'] = dict(rho=rho, p=p, n=len(rows))
        lines.append(f'| {dom} | {len(rows)} | {xk} | {yk} | {rho:+.3f} | {p:.3f} |')
out['correlations'] = corr
lines.append('')

# OLS with level controls
lines += ['### 控制成功率水平后的回归：gain ~ d + maxSR + |gap|', '', '| 场景 | d | 系数（每单位 d 的增益百分点） | 95% bootstrap CI |', '|---|---|---:|---|']
for dom in ['3d', 'aero']:
    rows = [r for r in R if r['dom'] == dom]
    y = np.array([r['gain'] for r in rows]); mx = np.array([r['mx'] for r in rows]); gp = np.array([r['gap'] for r in rows])
    for dk in ['d_nom', 'd_eff', 'd_beh']:
        d = np.array([r[dk] for r in rows]); sdd = d.std() + 1e-12
        b = ols_coef(y, [d / sdd, mx, gp])[1]
        bs = []
        groups = sorted({(r['st'], r['seed']) for r in rows})
        for _ in range(1000):  # cluster bootstrap over (structure, seed) groups
            pick = [groups[i] for i in rng.integers(0, len(groups), len(groups))]
            ids = np.concatenate([[i for i, r in enumerate(rows) if (r['st'], r['seed']) == g] for g in pick]).astype(int)
            bs.append(ols_coef(y[ids], [d[ids] / sdd, mx[ids], gp[ids]])[1])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out.setdefault('ols', {})[f'{dom}|{dk}'] = dict(coef_per_sd=b, ci=[lo, hi])
        lines.append(f'| {dom} | {dk}（每 1 个标准差） | {b:+.2f} | [{lo:+.2f}, {hi:+.2f}] |')
lines.append('')

# ---------- D. seed baseline vs effective-distance terciles ----------
lines += ['## D. 与种子对基线比较：按有效差异分三档', '',
          '| 场景 | 组 | 对数 | d_eff 范围 | 增益均值 | φ 均值 | 行为距离均值 |', '|---|---|---:|---|---:|---:|---:|']
for dom in ['3d', 'aero']:
    s = [r for r in S if r['dom'] == dom]
    lines.append(f"| {dom} | 种子对 | {len(s)} | 0 | {np.mean([r['gain'] for r in s]):+.2f} | {np.nanmean([r['phi'] for r in s]):.3f} | {np.mean([r['d_beh'] for r in s]):.2f} |")
    rows = sorted([r for r in R if r['dom'] == dom], key=lambda r: r['d_eff'])
    for name, part in zip(['奖励对·低', '奖励对·中', '奖励对·高'], np.array_split(np.arange(len(rows)), 3)):
        ps = [rows[i] for i in part]
        lines.append(f"| {dom} | {name} | {len(ps)} | {ps[0]['d_eff']:.3f}–{ps[-1]['d_eff']:.3f} | {np.mean([r['gain'] for r in ps]):+.2f} | "
                     f"{np.nanmean([r['phi'] for r in ps]):.3f} | {np.mean([r['d_beh'] for r in ps]):.2f} |")
lines.append('')
lines += ['## 覆盖范围', '', f"- 带日志的 PPO 训练：{sum(1 for k in stats if k.startswith('PPO/'))} 个；有回合矩阵的：{len(runs)} 个。",
          f"- 缺回合矩阵（未纳入 B–D）：{', '.join(missing) if missing else '无'}",
          f"- 同种子奖励对：{len(R)}；种子对：{len(S)}。", '- s0 的 11 月原始专家没有训练日志，不在本分析内。', '']
open(os.path.join(HERE, 'inert_terms_results.md'), 'w', encoding='utf-8').write('\n'.join(lines))
json.dump(out, open(os.path.join(HERE, 'inert_terms_results.json'), 'w', encoding='utf-8'), ensure_ascii=False, default=float)
print('\n'.join(lines))
