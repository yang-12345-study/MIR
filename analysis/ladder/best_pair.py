"""Strongest two-expert complementarity: one outcome-only (O00/O01) + one process (P01-P04) expert, same structure.
Pairs ranked by Hard union gain G0 = union SR - max SR. Selection-bias check: rank on half the cases (case_id parity),
report on the other half, both directions. Usage: python best_pair.py <raw_dir> <structure>"""
import glob, itertools, json, re, sys
import numpy as np
pat = re.compile(r'^(3d|aero)_([OP]\d\d)_(direct|pn_residual)_s(\d)$'); ST = sys.argv[2]
V = {}
for f in glob.glob(sys.argv[1] + '/*.json'):
    for e, r in json.load(open(f))['eval'].items():
        m = pat.match(e)
        if m and m[3] == ST: V[(m[1], m[2], int(m[4]))] = np.array([c == '1' for c in r['v']])
ev = np.arange(1000) % 2 == 0
nm = lambda k: f'{k[1]} s{k[2]}'
def g(a, b, m=slice(None)):
    A, Bv = V[a][m], V[b][m]; return 100 * (A | Bv).mean(), 100 * ((A | Bv).mean() - max(A.mean(), Bv.mean()))
for dom in ('3d', 'aero'):
    O = [k for k in V if k[0] == dom and k[1][0] == 'O' and V[k].mean() >= .10]
    P = [k for k in V if k[0] == dom and k[1][0] == 'P' and V[k].mean() >= .10]
    pairs = list(itertools.product(O, P))
    if not pairs: print(f'## {dom} {ST}: 无过程专家全部学不会，没有组合\n'); continue
    best = max(O + P, key=lambda k: V[k].mean())
    print(f'## {dom} {ST}：{len(O)} 个无过程 × {len(P)} 个有过程 = {len(pairs)} 对；最强单专家 {nm(best)} {100*V[best].mean():.1f}\n')
    print('| 排名 | 无过程 | SR | 有过程 | SR | 相同种子 | 并集 | G0 | 与最强单专家相比 |\n|---:|---|---:|---|---:|---|---:|---:|---:|')
    top = sorted(pairs, key=lambda p: -g(*p)[1])
    for i, (a, b) in enumerate(top[:8], 1):
        u, gg = g(a, b)
        print(f'| {i} | {nm(a)} | {100*V[a].mean():.1f} | {nm(b)} | {100*V[b].mean():.1f} | {"是" if a[2]==b[2] else "否"} | {u:.1f} | {gg:+.1f} | {u-100*V[best].mean():+.1f} |')
    bu = max(pairs, key=lambda p: g(*p)[0]); u, gg = g(*bu)
    print(f'\n- 并集最高的组合：{nm(bu[0])} + {nm(bu[1])}，并集 {u:.1f}，G0 {gg:+.1f}')
    allg = np.array([g(*p)[1] for p in pairs]); print(f'- 全部 {len(pairs)} 对的 G0：中位数 {np.median(allg):+.1f}，范围 {allg.min():+.1f} 到 {allg.max():+.1f}')
    # split-half: choose by G0 on one half, report on the other
    for name, sel, rep in (('偶数案例选、奇数案例测', ev, ~ev), ('奇数案例选、偶数案例测', ~ev, ev)):
        p = max(pairs, key=lambda q: g(*q, sel)[1]); print(f'- {name}：选中 {nm(p[0])} + {nm(p[1])}，选择半 G0 {g(*p, sel)[1]:+.1f}，测试半 G0 {g(*p, rep)[1]:+.1f}（测试半上全部组合的最大值 {max(g(*q, rep)[1] for q in pairs):+.1f}）')
    print()
