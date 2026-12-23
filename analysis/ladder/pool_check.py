"""Ladder pn_residual: (1) one-factor check rho(OP) vs sqrt(rho(S:O) rho(S:P)); (2) mean union SR of random pools by composition.
Usage: python pool_check.py <raw_dir>"""
import glob, itertools, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robust_check import tetra, X       # X: experts with Hard SR >= 10%
rng = np.random.default_rng(11)
print('## 单因子检验：ρ(无过程–有过程，不同种子) 与 √(ρ(S:O)·ρ(S:P))\n\n| 域 | ρ(S:O) | ρ(S:P) | 单因子预测 | 实测 ρ(LS:OP) | 实测 − 预测 | 95%CI（配对重抽样） |\n|---|---:|---:|---:|---:|---:|---|')
for d in ('3d', 'aero'):
    K = [k for k in X if k[0] == d and k[2] == 'pn_residual']
    g = {'SO': [], 'SP': [], 'OP': []}
    for a, b in itertools.combinations(K, 2):
        if a[3] == b[3]: continue
        oa, ob = a[1][0] == 'O', b[1][0] == 'O'
        if a[1] == b[1]: g['SO' if oa else 'SP'].append(tetra(X[a], X[b]))
        elif oa != ob: g['OP'].append(tetra(X[a], X[b]))
    v = {k: np.array(x) for k, x in g.items()}
    f = lambda so, sp, op: op.mean() - np.sqrt(max(so.mean(), 0) * max(sp.mean(), 0))
    bs = [f(*(rng.choice(v[k], len(v[k])) for k in ('SO', 'SP', 'OP'))) for _ in range(4000)]
    pred = np.sqrt(v['SO'].mean() * v['SP'].mean())
    print(f"| {d} | {v['SO'].mean():.3f} | {v['SP'].mean():.3f} | {pred:.3f} | {v['OP'].mean():.3f} | {f(v['SO'], v['SP'], v['OP']):+.3f} | [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}] |")
print('\n## 随机专家池的平均并集成功率（pn_residual，池内种子互不相同，%）\n\n| 域 | 池大小 | 组成 | 池数 | 平均单专家 SR | 平均并集 SR | 并集 − 池内最好 |\n|---|---:|---|---:|---:|---:|---:|')
for d in ('3d', 'aero'):
    K = [k for k in X if k[0] == d and k[2] == 'pn_residual']
    for n in (2, 3):
        res = {}
        for pool in itertools.combinations(K, n):
            if len({k[3] for k in pool}) < n: continue
            no = sum(k[1][0] == 'O' for k in pool); c = f'{no} 个无过程 + {n - no} 个有过程'
            u = np.logical_or.reduce([X[k] for k in pool]).mean(); s = [X[k].mean() for k in pool]
            res.setdefault(c, []).append((np.mean(s), u, u - max(s)))
        for c in sorted(res, key=lambda c: -int(c[0])):
            a = np.array(res[c]); print(f'| {d} | {n} | {c} | {len(a)} | {100*a[:,0].mean():.1f} | {100*a[:,1].mean():.1f} | {100*a[:,2].mean():+.1f} |')
