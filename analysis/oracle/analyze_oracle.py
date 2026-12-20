"""Oracle complementarity of expert pairs on hard_final_v1 (1000 cases/domain).

For a pair (X, Y): U = P(X or Y succeeds), gain = U - max(SR_X, SR_Y),
phi = correlation of the two per-case success vectors.
Families (same domain, every eligible pair):
  S  seed      : same algo/reward/structure, different seed
  R  reward    : same algo/structure/seed, different reward
  A  structure : same algo/reward/seed, direct vs pn_residual
  AB reward+structure : same algo/seed, different reward and structure
  ALG algorithm: same reward/structure/seed, different algorithm
Usage: python analyze_oracle.py <analysis_dir>
"""
import glob, itertools, json, os, re, sys
import numpy as np

D = sys.argv[1]
ROOT = os.path.dirname(D)
pat = re.compile(r'^(PPO|SAC|TD3)/(3d|aero)_(R\d\d)_(direct|pn_residual)_s(\d)$')
X = {}
for f in sorted(glob.glob(os.path.join(D, 'eval_vectors', '*.json'))):
    for k, v in json.load(open(f)).items():
        m = pat.match(k)
        if m: X[(m[1], m[2], m[3], m[4], int(m[5]))] = np.array([c == '1' for c in v['v']])
nov = json.load(open(os.path.join(ROOT, 'nov_s0_hard_vectors.json')))
for e, v in nov.items():
    dom, r, *s = e.split('_'); key = ('PPO', dom, r, '_'.join(s), 0)
    X.setdefault(key, np.array([c == '1' for c in v]))


def stats(a, b):
    sa, sb = a.mean(), b.mean(); u = (a | b).mean()
    phi = np.corrcoef(a, b)[0, 1] if 0 < sa < 1 and 0 < sb < 1 else np.nan
    return dict(sa=sa, sb=sb, mx=max(sa, sb), U=u, gain=u - max(sa, sb), phi=phi)


fam = {}
keys = sorted(X)
for k1, k2 in itertools.combinations(keys, 2):
    a1, d1, r1, s1, z1 = k1; a2, d2, r2, s2, z2 = k2
    if d1 != d2: continue
    same = (a1 == a2, r1 == r2, s1 == s2, z1 == z2)
    f = {(True, True, True, False): 'S', (True, False, True, True): 'R', (True, True, False, True): 'A',
         (True, False, False, True): 'AB', (False, True, True, True): 'ALG'}.get(same)
    if f is None: continue
    if f == 'R' or f == 'AB' or f == 'A' or f == 'S': f = f + '_' + a1
    else: f = f + '_' + '-'.join(sorted((a1, a2)))
    fam.setdefault((f, d1), []).append(dict(stats(X[k1], X[k2]), pair=['/'.join(map(str, k1)), '/'.join(map(str, k2))]))


def summ(rows):
    g = np.array([r['gain'] for r in rows]) * 100; mx = np.array([r['mx'] for r in rows]) * 100
    ph = np.array([r['phi'] for r in rows])
    return dict(n=len(rows), gain_mean=g.mean(), gain_median=float(np.median(g)), gain_ge5=float((g >= 5).mean()),
                max_sr_mean=mx.mean(), phi_mean=float(np.nanmean(ph)))


out = {}
lines = ['| 类型 | 域 | 对数 | 并集增益均值 | 中位数 | 增益≥5 点占比 | 两者较好者均值 SR | 相关系数 φ |', '|---|---|---:|---:|---:|---:|---:|---:|']
for (f, d) in sorted(fam):
    s = summ(fam[(f, d)]); out[f'{f}|{d}'] = dict(s, pairs=fam[(f, d)])
    lines.append(f"| {f} | {d} | {s['n']} | {s['gain_mean']:+.1f} | {s['gain_median']:+.1f} | {s['gain_ge5']*100:.0f}% | {s['max_sr_mean']:.1f} | {s['phi_mean']:.2f} |")

# Level-matched comparison: regress gain on family dummies + max SR + |gap|, per domain, PPO only.
reg = []
for d in ('3d', 'aero'):
    rows = [(f, r) for (f, dd), rs in fam.items() if dd == d and f.endswith('PPO') for r in rs]
    if not rows: continue
    fams = sorted({f for f, _ in rows}); base = 'S_PPO' if 'S_PPO' in fams else fams[0]
    others = [f for f in fams if f != base]
    Xm = np.array([[1, r['mx'], abs(r['sa'] - r['sb'])] + [int(f == o) for o in others] for f, r in rows])
    y = np.array([r['gain'] for _, r in rows])
    beta = np.linalg.lstsq(Xm, y, rcond=None)[0]
    reg.append(f"- {d}（PPO，基准={base}，控制较好者 SR 与两者差距）：" + '；'.join(f"{o} 比 {base} {beta[3+i]*100:+.1f} 点" for i, o in enumerate(others)))

experts = {f'{k[0]}/{k[1]}_{k[2]}_{k[3]}_s{k[4]}': round(float(v.mean()) * 100, 1) for k, v in X.items()}
json.dump(dict(families=out, experts=experts), open(os.path.join(D, 'oracle_complementarity.json'), 'w'), ensure_ascii=False, default=float)
cnt = {}
for k in X: cnt[k[0]] = cnt.get(k[0], 0) + 1
txt = f"专家数：{cnt}\n\n" + '\n'.join(lines) + '\n\n' + '\n'.join(reg) + '\n'
open(os.path.join(D, 'oracle_complementarity.md'), 'w', encoding='utf-8').write(txt)
print(txt)

# Three-expert pools (PPO): 3 seeds of one reward vs 3 rewards at one seed, same domain/structure.
tri = ['', '## 三专家池（PPO，同域同结构）', '| 池类型 | 域 | 池数 | 并集−最好者 均值 | 最好者 SR 均值 |', '|---|---|---:|---:|---:|']
for d in ('3d', 'aero'):
    seedp, rewp = [], []
    for z in ('direct', 'pn_residual'):
        for r in [f'R{i:02d}' for i in range(10)]:
            ks = [('PPO', d, r, z, s) for s in (0, 1, 2)]
            if all(k in X for k in ks): seedp.append([X[k] for k in ks])
        for s in (0, 1, 2):
            rs = [r for r in [f'R{i:02d}' for i in range(10)] if ('PPO', d, r, z, s) in X]
            for c in itertools.combinations(rs, 3): rewp.append([X[('PPO', d, r, z, s)] for r in c])
    for name, P in (('3 个种子（同奖励）', seedp), ('3 个奖励（同种子）', rewp)):
        if not P: continue
        g = [100 * (np.logical_or.reduce(p).mean() - max(v.mean() for v in p)) for p in P]
        b = [100 * max(v.mean() for v in p) for p in P]
        tri.append(f'| {name} | {d} | {len(P)} | {np.mean(g):+.1f} | {np.mean(b):.1f} |')
t2 = '\n'.join(tri) + '\n'
open(os.path.join(D, 'oracle_complementarity.md'), 'a', encoding='utf-8').write(t2)
print(t2)
