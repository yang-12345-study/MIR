"""Noise vs structural complementarity from perturbation-stability evals.

Input: <dir>/*.json from eval_perturb.py (PLAN: j=0 unperturbed, j=1..4 micro, j=5..8 small).
For a draw set D (micro = {0,1,2,3,4}, small = {0,5,6,7,8}) and experts X, Y:
  oracle gain    G   = mean_j [ mean_c (X_cj | Y_cj) ] - max(SRbar_X, SRbar_Y)      (paired draws)
  structural Gs      = cross-fitted: per case pick the expert with higher success over the
                       other draws (tie -> higher overall SRbar), score it on the held-out draw;
                       mean over folds - max(SRbar)
  noise      Gn  = G - Gs
  self pair (X with itself, different draws j != k): Gself = mean_{j!=k} mean_c (X_cj | X_ck) - SRbar_X
Families (same domain, PPO, seeds 1-2, R05 excluded):
  S  : same reward+structure, different seed
  R  : same structure+seed, different reward
  RS : same structure, different reward AND different seed
  A  : same reward+seed, different structure
Case bootstrap (B=1000) for family means and the excess RS-S, R-S.
Usage: python analyze_perturb.py <results_dir> <out_prefix>
"""
import glob, itertools, json, os, re, sys
import numpy as np

D, OUT = sys.argv[1], sys.argv[2]
pat = re.compile(r'^(3d|aero)_(R\d\d)_(direct|pn_residual)_s(\d)$')
X = {}
for f in sorted(glob.glob(os.path.join(D, '*.json'))):
    e = os.path.basename(f)[:-5]; m = pat.match(e)
    if not m or m[2] == 'R05': continue
    d = json.load(open(f))
    V = np.array([[c == '1' for c in d['vectors'][str(j)]] for j in range(9)])  # 9 x 1000
    X[(m[1], m[2], m[3], int(m[4]))] = V
print('experts', len(X))
SETS = {'micro': [0, 1, 2, 3, 4], 'small': [0, 5, 6, 7, 8]}
rng = np.random.default_rng(20261218)
B = 1000
W = {dom: None for dom in ('3d', 'aero')}


def boot_weights(n):
    idx = rng.integers(0, n, size=(B, n))
    w = np.zeros((B, n)); np.add.at(w, (np.repeat(np.arange(B), n), idx.ravel()), 1.0)
    return w / n


def pair_arrays(A, Bv, draws):
    a = A[draws].astype(float); b = Bv[draws].astype(float)          # k x n
    u = (A[draws] | Bv[draws]).mean(0)                                 # per-case paired-union rate
    xa, xb = a.mean(0), b.mean(0)
    k = len(draws); s = np.zeros(a.shape[1])
    tie_a = xa.mean() >= xb.mean()
    for i in range(k):
        rest = [t for t in range(k) if t != i]
        pa, pb = a[rest].mean(0), b[rest].mean(0)
        pick_a = (pa > pb) | ((pa == pb) & tie_a)
        s += np.where(pick_a, a[i], b[i])
    s /= k
    return u, xa, xb, s


def gains(w, u, xa, xb, s):
    # w: (B or 1) x n weights; returns G, Gs arrays
    mu, ma, mb, ms = w @ u, w @ xa, w @ xb, w @ s
    mx = np.maximum(ma, mb)
    return mu - mx, ms - mx


def family(k1, k2):
    d1, r1, s1, z1 = k1; d2, r2, s2, z2 = k2
    if d1 != d2: return None
    if r1 == r2 and s1 == s2 and z1 != z2: return 'S'
    if r1 != r2 and s1 == s2 and z1 == z2: return 'R'
    if r1 != r2 and s1 == s2 and z1 != z2: return 'RS'
    if r1 == r2 and s1 != s2 and z1 == z2: return 'A'
    return None


res = {}; lines = []
for sname, draws in SETS.items():
    for dom in ('3d', 'aero'):
        keys = sorted(k for k in X if k[0] == dom)
        if len(keys) < 2: continue
        n = X[keys[0]].shape[1]
        wb = boot_weights(n); w1 = np.full((1, n), 1.0 / n)
        fam = {}
        for k1, k2 in itertools.combinations(keys, 2):
            f = family(k1, k2)
            if f: fam.setdefault(f, []).append(pair_arrays(X[k1], X[k2], draws))
        # self pairs: different draws of the same expert
        selfg, flip = [], []
        for k in keys:
            V = X[k][draws]; sr = V.mean()
            g = [(V[i] | V[j]).mean() - sr for i in range(len(draws)) for j in range(len(draws)) if i != j]
            selfg.append(np.mean(g)); flip.append((V.min(0) != V.max(0)).mean())
        out = dict(self_gain=100 * float(np.mean(selfg)), flip_rate=100 * float(np.mean(flip)),
                   orig_sr=100 * float(np.mean([X[k][0].mean() for k in keys])), n_experts=len(keys))
        bootG, bootGs = {}, {}
        pairG, pairGs = {}, {}
        for f, rows in fam.items():
            G1 = np.array([gains(w1, *r)[0][0] for r in rows]); Gs1 = np.array([gains(w1, *r)[1][0] for r in rows])
            gb = np.mean([gains(wb, *r)[0] for r in rows], axis=0); gsb = np.mean([gains(wb, *r)[1] for r in rows], axis=0)
            bootG[f], bootGs[f] = gb, gsb
            pairG[f], pairGs[f] = G1, Gs1
            out[f] = dict(n=len(rows), G=100 * G1.mean(), Gs=100 * Gs1.mean(), Gn=100 * (G1 - Gs1).mean(),
                          G_ci=[100 * np.percentile(gb, 2.5), 100 * np.percentile(gb, 97.5)],
                          Gs_ci=[100 * np.percentile(gsb, 2.5), 100 * np.percentile(gsb, 97.5)])
        for f in ('R', 'RS', 'A'):
            if f in bootG and 'S' in bootG:
                for q, bb in (('G', bootG), ('Gs', bootGs)):
                    dlt = 100 * (bb[f] - bb['S'])
                    pg = pairG if q == 'G' else pairGs
                    pd_ = [100 * (rng.choice(pg[f], len(pg[f])).mean() - rng.choice(pg['S'], len(pg['S'])).mean()) for _ in range(B)]
                    out[f'{f}-S_{q}'] = dict(mean=float(dlt.mean()), ci=[float(np.percentile(dlt, 2.5)), float(np.percentile(dlt, 97.5))],
                                             pair_ci=[float(np.percentile(pd_, 2.5)), float(np.percentile(pd_, 97.5))])
        res[f'{sname}|{dom}'] = out

# unperturbed (j=0) family gains on the same expert set, for reference
ref = {}
for dom in ('3d', 'aero'):
    keys = sorted(k for k in X if k[0] == dom); fam = {}
    for k1, k2 in itertools.combinations(keys, 2):
        f = family(k1, k2)
        if f:
            a, b = X[k1][0], X[k2][0]
            fam.setdefault(f, []).append((a | b).mean() - max(a.mean(), b.mean()))
    ref[dom] = {f: 100 * float(np.mean(v)) for f, v in fam.items()}
res['unperturbed_j0'] = ref

L = ['# 扰动稳定性：噪声互补 vs 结构互补', '',
     f'专家：PPO s1/s2，剔除 R05；共 {len(X)} 个。G=单次 oracle 增益（配对扰动），Gs=交叉拟合结构性增益，Gn=G−Gs（噪声部分）。单位：百分点。', '']
for key, o in res.items():
    if key == 'unperturbed_j0': continue
    L += [f'## {key}', '', f"专家数 {o['n_experts']}，平均成功率 {o['orig_sr']:.1f}，结果会翻转的案例比例 {o['flip_rate']:.1f}%，自身对噪声增益 {o['self_gain']:+.2f}", '',
          '| 族 | 对数 | G | G 95%CI | Gs | Gs 95%CI | Gn | Gs/G |', '|---|---:|---:|---|---:|---|---:|---:|']
    for f in ('S', 'R', 'RS', 'A'):
        if f in o:
            r = o[f]
            L.append(f"| {f} | {r['n']} | {r['G']:+.2f} | [{r['G_ci'][0]:+.2f}, {r['G_ci'][1]:+.2f}] | {r['Gs']:+.2f} | [{r['Gs_ci'][0]:+.2f}, {r['Gs_ci'][1]:+.2f}] | {r['Gn']:+.2f} | {r['Gs'] / r['G']:.2f} |")
    L.append('')
    for f in ('R', 'RS', 'A'):
        for q in ('G', 'Gs'):
            kk = f'{f}-S_{q}'
            if kk in o: L.append(f"- {f}−S（{q}）：{o[kk]['mean']:+.2f}；案例重抽样 CI [{o[kk]['ci'][0]:+.2f}, {o[kk]['ci'][1]:+.2f}]；专家对重抽样 CI [{o[kk]['pair_ci'][0]:+.2f}, {o[kk]['pair_ci'][1]:+.2f}]")
    L.append('')
L += ['## 未扰动（j=0）同一专家集合上的族增益', '']
for dom, v in ref.items():
    L.append(f"- {dom}：" + '，'.join(f'{f} {g:+.2f}' for f, g in sorted(v.items())))
open(OUT + '.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
json.dump(res, open(OUT + '.json', 'w'), indent=1, default=float)
print('\n'.join(L))
