"""Robustness checks for the ladder: tetrachoric correlation per pair (SR-invariant under a latent-normal model),
and partner value (same anchor expert, union gain from different kinds of partners).
Usage: python robust_check.py <raw_dir>"""
import glob, itertools, json, os, re, sys
import numpy as np
from statistics import NormalDist
nd = NormalDist(); pat = re.compile(r'^(3d|aero)_([OP]\d\d)_(direct|pn_residual)_s(\d)$')
X = {}
for f in glob.glob(os.path.join(sys.argv[1], '*.json')):
    for e, r in json.load(open(f))['eval'].items():
        m = pat.match(e)
        if m: X[(m[1], m[2], m[3], int(m[4]))] = np.array([c == '1' for c in r['v']])
X = {k: v for k, v in X.items() if v.mean() >= 0.10}
rng = np.random.default_rng(7)
# bivariate normal CDF via Gauss-Legendre on the correlation integral
gx, gw = np.polynomial.legendre.leggauss(40)
def bvn(h, k, r):          # P(Z1<h, Z2<k) with corr r
    t = 0.5 * (gx + 1) * r; w = 0.5 * gw * r
    return nd.cdf(h) * nd.cdf(k) + np.sum(w * np.exp(-(h * h - 2 * t * h * k + k * k) / (2 * (1 - t * t))) / (2 * np.pi * np.sqrt(1 - t * t)))
def tetra(a, b):
    p11 = np.mean(a & b); pa, pb = a.mean(), b.mean(); h, k = nd.inv_cdf(pa), nd.inv_cdf(pb)
    lo, hi = -0.999, 0.999
    for _ in range(60):
        m = (lo + hi) / 2
        if bvn(h, k, m) < p11: lo = m
        else: hi = m
    return (lo + hi) / 2
def fam(k1, k2):
    if k1[0] != k2[0] or k1[2] != k2[2]: return None
    if k1[1] == k2[1]: return ('S:O' if k1[1][0] == 'O' else 'S:P') if k1[3] != k2[3] else None
    o1, o2 = k1[1][0] == 'O', k2[1][0] == 'O'
    c = 'OO' if o1 and o2 else ('OP' if o1 or o2 else 'PP')
    return ('L' if k1[3] == k2[3] else 'LS') + ':' + c
if __name__ == '__main__':
    rows = []
    for k1, k2 in itertools.combinations(sorted(X), 2):
        f = fam(k1, k2)
        if f: rows.append((k1[0], k1[2], f, tetra(X[k1], X[k2])))
    print('## 四分相关 ρ（越低越互补；配对重抽样 95%CI）\n\n| 域 | 结构 | 族 | 对数 | ρ 均值 | 95%CI | 与 S:P（有过程级换种子）之差 | 95%CI |\n|---|---|---|---:|---:|---|---:|---|')
    for d in ('3d', 'aero'):
        for st in ('direct', 'pn_residual'):
            g = {}
            for dd, s, f, r in rows:
                if dd == d and s == st: g.setdefault(f, []).append(r)
            S = np.array(g.get('S:P', []))
            for f in ['S:P', 'S:O', 'L:OO', 'LS:OO', 'L:OP', 'LS:OP', 'L:PP', 'LS:PP']:
                if f not in g: continue
                v = np.array(g[f]); bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
                dif = [rng.choice(v, len(v)).mean() - rng.choice(S, len(S)).mean() for _ in range(2000)]
                print(f'| {d} | {st} | {f} | {len(v)} | {v.mean():.3f} | [{np.percentile(bs,2.5):.3f}, {np.percentile(bs,97.5):.3f}] | ' +
                      ('—' if f == 'S:P' else f'{v.mean()-S.mean():+.3f} | [{np.percentile(dif,2.5):+.3f}, {np.percentile(dif,97.5):+.3f}]') + (' | — |' if f == 'S:P' else ' |'))
