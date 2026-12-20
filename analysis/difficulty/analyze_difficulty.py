"""Complementarity vs difficulty band (Easy/Medium/Hard/XHard), seed control, noise floor.

Inputs (same dir): primary.json (primary machine), replicate.json (replicate machine, optional),
both gathered from driver.py outputs.  R05 is excluded.
Pair families (same domain):
  S  : same reward & structure, different seed
  R  : same structure & seed, different reward
  A  : same reward & seed, direct vs pn_residual
  AB : same seed, different reward & structure
gain = U - max(SR) = P(stronger fails, weaker succeeds); ngain = gain / min(1-SRmax, SRmin).
"""
import itertools, json, os, re, sys
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
BANDS = ['easy', 'medium', 'hard', 'xhard']; BN = dict(easy='Easy', medium='Medium', hard='Hard', xhard='外推')
pat = re.compile(r'^(3d|aero)_(R\d\d)_(direct|pn_residual)_s(\d)$'); EXCL = {'R05'}
B = int(os.environ.get('BOOT', 1000)); rng = np.random.default_rng(20261218)
P = json.load(open(os.path.join(D, 'primary.json')))
Q = json.load(open(os.path.join(D, 'replicate.json'))) if os.path.exists(os.path.join(D, 'replicate.json')) else None


def mat(src, band, dom):
    V = src['vectors'].get(band, {})
    keys = sorted(k for k in V if pat.match(k) and pat.match(k)[1] == dom and pat.match(k)[2] not in EXCL)
    return keys, np.array([[c == '1' for c in V[k]] for k in keys], bool)


def family(k1, k2):
    _, r1, s1, z1 = pat.match(k1).groups(); _, r2, s2, z2 = pat.match(k2).groups()
    return {(True, True, False): 'S', (False, True, True): 'R', (True, False, True): 'A', (False, False, True): 'AB'}.get((r1 == r2, s1 == s2, z1 == z2))


def pair_stats(M, I, J):
    sa, sb = M[I].mean(1), M[J].mean(1); U = (M[I] | M[J]).mean(1)
    mx, mn = np.maximum(sa, sb), np.minimum(sa, sb); g = U - mx
    room = np.minimum(1 - mx, mn)
    ng = np.where(room > 0, g / np.where(room > 0, room, 1), np.nan)
    return g, ng, mx, np.abs(sa - sb)


def phi(a, b):
    return np.corrcoef(a, b)[0, 1] if 0 < a.mean() < 1 and 0 < b.mean() < 1 else np.nan


def ols_coef(g, fam, mx, gap, target, w=None):
    X = np.column_stack([np.ones_like(g), (fam == target).astype(float), mx, gap])
    sw = np.sqrt(np.ones_like(g) if w is None else w)
    return np.linalg.lstsq(X * sw[:, None], g * sw, rcond=None)[0][1]


res = {}; lines = []
for dom in ['3d', 'aero']:
    for band in BANDS:
        keys, M = mat(P, band, dom)
        if len(keys) < 4: continue
        pairs = [(i, j, family(keys[i], keys[j])) for i, j in itertools.combinations(range(len(keys)), 2)]
        pairs = [p for p in pairs if p[2]]
        I = np.array([p[0] for p in pairs]); J = np.array([p[1] for p in pairs]); F = np.array([p[2] for p in pairs])
        g, ng, mx, gap = pair_stats(M, I, J)
        ph = np.array([phi(M[i], M[j]) for i, j in zip(I, J)])
        row = dict(n_experts=len(keys), sr_mean=float(M.mean() * 100), sr_min=float(M.mean(1).min() * 100), sr_max=float(M.mean(1).max() * 100), fam={})
        for f in ['S', 'R', 'A', 'AB']:
            m = F == f
            row['fam'][f] = dict(n=int(m.sum()), gain=float(g[m].mean() * 100), ngain=float(np.nanmean(ng[m])), phi=float(np.nanmean(ph[m])))
        # two-way bootstrap: resample cases AND reward ids (pair weight = product of reward multiplicities)
        rid = lambda k: pat.match(k)[2]
        RS = sorted({rid(k) for k in keys}); ri1 = np.array([RS.index(rid(keys[i])) for i in I]); ri2 = np.array([RS.index(rid(keys[j])) for j in J])
        bs = {k: [] for k in ['R-S', 'A-S', 'AB-S', 'nR-nS', 'lvl_R', 'lvl_A']}
        for _ in range(B):
            idx = rng.integers(0, M.shape[1], M.shape[1]); Mb = M[:, idx]
            cnt = np.bincount(rng.integers(0, len(RS), len(RS)), minlength=len(RS)).astype(float)
            w = np.where(ri1 == ri2, cnt[ri1], cnt[ri1] * cnt[ri2])
            gb, ngb, mxb, gapb = pair_stats(Mb, I, J)
            wm = lambda x, m: np.nansum(x[m] * w[m]) / max(np.sum(w[m] * ~np.isnan(x[m])), 1e-12)
            mS = wm(gb, F == 'S')
            bs['R-S'].append(wm(gb, F == 'R') - mS); bs['A-S'].append(wm(gb, F == 'A') - mS); bs['AB-S'].append(wm(gb, F == 'AB') - mS)
            bs['nR-nS'].append(wm(ngb, F == 'R') - wm(ngb, F == 'S'))
            for key, tgt in (('lvl_R', 'R'), ('lvl_A', 'A')):
                m = np.isin(F, ['S', tgt]) & (w > 0)
                bs[key].append(ols_coef(gb[m], F[m], mxb[m], gapb[m], tgt, w[m]))
        point = {'R-S': row['fam']['R']['gain'] - row['fam']['S']['gain'], 'A-S': row['fam']['A']['gain'] - row['fam']['S']['gain'],
                 'AB-S': row['fam']['AB']['gain'] - row['fam']['S']['gain'], 'nR-nS': row['fam']['R']['ngain'] - row['fam']['S']['ngain'],
                 'lvl_R': ols_coef(g[np.isin(F, ['S', 'R'])], F[np.isin(F, ['S', 'R'])], mx[np.isin(F, ['S', 'R'])], gap[np.isin(F, ['S', 'R'])], 'R') * 100,
                 'lvl_A': ols_coef(g[np.isin(F, ['S', 'A'])], F[np.isin(F, ['S', 'A'])], mx[np.isin(F, ['S', 'A'])], gap[np.isin(F, ['S', 'A'])], 'A') * 100}
        scale = {'nR-nS': 1}
        row['diff'] = {k: dict(point=point[k], lo=float(np.percentile(v, 2.5) * scale.get(k, 100)), hi=float(np.percentile(v, 97.5) * scale.get(k, 100))) for k, v in bs.items()}
        # additive decomposition of gain over empirical case hardness (mean success over all experts)
        pc = M.mean(0); bins = [0, .2, .4, .6, .8, 1.0001]
        stronger = np.where(M[I].mean(1) >= M[J].mean(1), I, J); weaker = np.where(stronger == I, J, I)
        comp = (~M[stronger]) & M[weaker]
        dec = {}
        for lo, hi in zip(bins[:-1], bins[1:]):
            c = (pc >= lo) & (pc < hi)
            dec[f'{lo:.1f}-{min(hi,1):.1f}'] = dict(cases=int(c.sum()), **{f: float(comp[F == f][:, c].sum(1).mean() / M.shape[1] * 100) for f in ['S', 'R', 'A']})
        row['hardness_decomp'] = dec
        # noise floor: same expert, replicate machine
        if Q is not None and band in Q['vectors']:
            kq, Mq = mat(Q, band, dom); common = [k for k in keys if k in kq]
            if common:
                a = M[[keys.index(k) for k in common]]; b = Mq[[kq.index(k) for k in common]]
                flips = (a != b).mean(1); selfg = (a | b).mean(1) - np.maximum(a.mean(1), b.mean(1))
                row['noise'] = dict(n=len(common), flip_rate=float(flips.mean() * 100), self_gain=float(selfg.mean() * 100), self_gain_max=float(selfg.max() * 100))
                # replicate-machine family gains (same pairs)
                gq, *_ = pair_stats(Mq, np.array([kq.index(keys[i]) if keys[i] in kq else -1 for i in I]), np.array([kq.index(keys[j]) if keys[j] in kq else -1 for j in J]))
                ok = np.array([keys[i] in kq and keys[j] in kq for i, j in zip(I, J)])
                if ok.all(): row['replicate'] = {f: float(gq[F == f].mean() * 100) for f in ['S', 'R', 'A', 'AB']}
        res[f'{dom}|{band}'] = row

out = ['# 互补性随难度的变化（自动生成表）', '', '同一台机器评测全部难度档；R05 已剔除；括号内为按案例和奖励两层 bootstrap 的 95% CI。', '']
out += ['| 场景 | 难度 | 专家数 | 平均 SR | 种子对增益 | 奖励对增益 | 结构对增益 | 奖励−种子 | 结构−种子 | 水平匹配后奖励−种子 | 归一化增益 种子/奖励 | φ 种子/奖励 | 噪声下限（自身对增益 / 翻转率） |',
        '|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|']
for k, r in res.items():
    dom, band = k.split('|'); f = r['fam']; d = r['diff']
    nz = f"{r['noise']['self_gain']:.1f} / {r['noise']['flip_rate']:.1f}%" if 'noise' in r else '—'
    out.append(f"| {dom} | {BN[band]} | {r['n_experts']} | {r['sr_mean']:.1f} | {f['S']['gain']:+.1f} | {f['R']['gain']:+.1f} | {f['A']['gain']:+.1f} | "
               f"{d['R-S']['point']:+.1f} [{d['R-S']['lo']:+.1f}, {d['R-S']['hi']:+.1f}] | {d['A-S']['point']:+.1f} [{d['A-S']['lo']:+.1f}, {d['A-S']['hi']:+.1f}] | "
               f"{d['lvl_R']['point']:+.1f} [{d['lvl_R']['lo']:+.1f}, {d['lvl_R']['hi']:+.1f}] | {f['S']['ngain']:.3f} / {f['R']['ngain']:.3f} | {f['S']['phi']:.2f} / {f['R']['phi']:.2f} | {nz} |")
out += ['', '## 按案例经验难度分解增益（每对的平均贡献，百分点；经验难度 = 全部专家在该案例上的平均成功率）', '']
for k, r in res.items():
    dom, band = k.split('|')
    out.append(f"**{dom} {BN[band]}**：" + '；'.join(f"p∈{b}（{v['cases']} 例）S {v['S']:.2f} / R {v['R']:.2f} / A {v['A']:.2f}" for b, v in r['hardness_decomp'].items()))
    out.append('')
open(os.path.join(D, 'difficulty_tables.md'), 'w', encoding='utf-8').write('\n'.join(out))
json.dump(res, open(os.path.join(D, 'difficulty_results.json'), 'w'), indent=1)
print('\n'.join(out))
