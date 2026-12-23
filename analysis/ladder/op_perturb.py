"""Noise vs structural complementarity for outcome-only + process pairs (pn_residual), from eval_perturb.py outputs.
Per expert: flip rate = share of cases whose outcome under a perturbation (j1-4 micro, j5-8 small) differs from j0.
Per pair: G0 (Hard), Gm (union gain averaged over j0-4), Gs (cross-fitted structural gain, as analyze_perturb.py), Gn = Gm - Gs.
Also checks j0 against the training-host Hard records.
Usage: python op_perturb.py <perturb_out_dir> <raw_dir> <out_prefix>
"""
import glob, itertools, json, os, re, sys
import numpy as np
OUTD, RAWD, PREF = sys.argv[1:4]
pat = re.compile(r'^(3d|aero)_([OP]\d\d)_(direct|pn_residual)_s(\d)$')
OL = ('O00', 'O01'); MICRO = [0, 1, 2, 3, 4]; rng = np.random.default_rng(5); B = 2000
X = {}
for f in glob.glob(os.path.join(OUTD, '*.json')):
    m = pat.match(os.path.basename(f)[:-5])
    if m: X[(m[1], m[2], m[3], int(m[4]))] = np.array([[c == '1' for c in json.load(open(f))['vectors'][str(j)]] for j in range(9)])
raw = {}
for f in glob.glob(os.path.join(RAWD, '*.json')):
    for e, r in json.load(open(f))['eval'].items():
        m = pat.match(e)
        if m: raw[(m[1], m[2], m[3], int(m[4]))] = np.array([c == '1' for c in r['v']])
flips = {k: int((X[k][0] != raw[k]).sum()) for k in X if k in raw}
L = ['# 无过程 + 有过程：噪声互补与结构互补（扰动评测；自动生成表）', '',
     f'- 扰动评测专家 {len(X)} 个；j0 与训练机 Hard 记录逐位相同的 {sum(v == 0 for v in flips.values())}/{len(flips)} 个，最大翻转 {max(flips.values()) if flips else "—"}。',
     '- 微扰 j1–4：初始位置 10 m、航向 0.25°；小扰动 j5–8：50 m、1°。翻转率 = 扰动后结果与 j0 不同的案例比例。', '']


def ci(x): return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def gains(A, Bv):
    a, b = A[MICRO].astype(float), Bv[MICRO].astype(float); k = len(MICRO)
    xa, xb = a.mean(0), b.mean(0); um = (A[MICRO] | Bv[MICRO]).mean()
    tie_a = xa.mean() >= xb.mean(); s = np.zeros(A.shape[1])
    for i in range(k):
        rest = [t for t in range(k) if t != i]; pa, pb = a[rest].mean(0), b[rest].mean(0)
        s += np.where((pa > pb) | ((pa == pb) & tie_a), a[i], b[i])
    best = max(xa.mean(), xb.mean())
    return dict(G0=100 * ((A[0] | Bv[0]).mean() - max(A[0].mean(), Bv[0].mean())), Gm=100 * (um - best), Gs=100 * ((s / k).mean() - best))


for st in ('pn_residual', 'direct'):
    for dom in ('3d', 'aero'):
        K = sorted(k for k in X if k[0] == dom and k[2] == st and X[k][0].mean() >= 0.10)
        if not K: continue
        L += [f'## {dom} {st}', '', '| 组 | 专家数 | Hard SR | 微扰翻转率 % | 小扰动翻转率 % |', '|---|---:|---:|---:|---:|']
        for nm, sel in (('无过程', lambda k: k[1] in OL), ('有过程', lambda k: k[1] not in OL)):
            ks = [k for k in K if sel(k)]
            if not ks: continue
            fm = [100 * np.mean([(X[k][j] != X[k][0]).mean() for j in (1, 2, 3, 4)]) for k in ks]
            fs = [100 * np.mean([(X[k][j] != X[k][0]).mean() for j in (5, 6, 7, 8)]) for k in ks]
            L.append(f'| {nm} | {len(ks)} | {100 * np.mean([X[k][0].mean() for k in ks]):.1f} | {np.mean(fm):.2f}（{min(fm):.2f}–{max(fm):.2f}） | {np.mean(fs):.2f}（{min(fs):.2f}–{max(fs):.2f}） |')
        fam = {}
        for a, b in itertools.combinations(K, 2):
            oa, ob = a[1] in OL, b[1] in OL
            if a[3] == b[3]: continue                                   # different seeds only
            g = ('OP' if oa != ob else ('OO' if oa else 'PP')) + ('-S' if a[1] == b[1] else '-LS')
            fam.setdefault(g, []).append(gains(X[a], X[b]))
        L += ['', '| 族 | 对数 | G0 | Gm | Gs（结构） | Gn = Gm − Gs（噪声） | 噪声占比 | Gs − PP-S | 95%CI |', '|---|---:|---:|---:|---:|---:|---:|---:|---|']
        base = [r['Gs'] for r in fam.get('PP-S', [])]
        for g in ('OP-LS', 'PP-S', 'PP-LS', 'OO-S', 'OO-LS'):
            if g not in fam: continue
            r = fam[g]; m = {q: np.mean([x[q] for x in r]) for q in ('G0', 'Gm', 'Gs')}
            v = np.array([x['Gs'] for x in r])
            d = '—' if g == 'PP-S' or not base else f"{v.mean() - np.mean(base):+.2f} | {tuple(round(x, 2) for x in ci([rng.choice(v, len(v)).mean() - rng.choice(base, len(base)).mean() for _ in range(B)]))}"
            L.append(f"| {g} | {len(r)} | {m['G0']:+.2f} | {m['Gm']:+.2f} | {m['Gs']:+.2f} | {m['Gm'] - m['Gs']:+.2f} | {100 * (m['Gm'] - m['Gs']) / m['Gm']:.0f}% | " + (d if d != '—' else '— | —') + ' |')
        L.append('')
open(PREF + '.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
