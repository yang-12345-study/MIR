"""Outcome-only (O00/O01) + process (P01-P04) complementarity, pn_residual structure.

Target family OP: one outcome-only and one process expert, different seeds (OP-L: same seed, reported separately).
Controls: PP-S (process, same level, other seed), PP-LS (process, other level and seed), OO-S, OO-LS.
Sections: level matrix (tetrachoric rho, G0, union) / disagreement mechanism (termination, steps, geometry, handedness) /
exploitability (5-fold selector on the t=0 observation, folds = case_id % 5, shuffled-label null).
Usage: python op_complementarity.py <raw_dir> <hard_features.json> <out_prefix>
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import glob, itertools, json, re, sys
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robust_check import tetra

RAWD, FEAT, PREF = sys.argv[1:4]
pat = re.compile(r'^(3d|aero)_([OP]\d\d)_(direct|pn_residual)_s(\d)$')
OL, PL = ['O00', 'O01'], ['P01', 'P02', 'P03', 'P04']; DOMS = ('3d', 'aero'); ST = 'pn_residual'
FAILS = ['caught', 'oob', 'crash', 'timeout']; FN = dict(caught='被捕', oob='越界', crash='坠地', timeout='超时')
rng = np.random.default_rng(20261221); B = 2000
raw = {}
for f in glob.glob(os.path.join(RAWD, '*.json')):
    for e, r in json.load(open(f))['eval'].items():
        m = pat.match(e)
        if m and m[3] == ST: raw[(m[1], m[2], int(m[4]))] = r
V = {k: np.array([c == '1' for c in r['v']]) for k, r in raw.items()}
FL = {k: np.array(r['flag']) for k, r in raw.items()}; STP = {k: np.array(r['steps']) for k, r in raw.items()}
V = {k: v for k, v in V.items() if v.mean() >= 0.10}
F = json.load(open(FEAT))
OBS = {d: np.array([r['obs'] for r in F[d]], float) for d in DOMS}
GEO = {d: np.array([r['geo'] for r in F[d]], float) for d in DOMS}
EPOS = {d: np.array([r['e_pos'] for r in F[d]], float) for d in DOMS}
for d in DOMS: assert [r['case_id'] for r in F[d]] == list(range(1000))
FOLD = np.arange(1000) % 5


def fam(a, b):
    oa, ob = a[1] in OL, b[1] in OL
    same_l, same_s = a[1] == b[1], a[2] == b[2]
    if same_l and same_s: return None
    kind = 'OO' if oa and ob else ('PP' if not oa and not ob else 'OP')
    return f"{kind}-{'S' if same_l else ('L' if same_s else 'LS')}"


def ci(x): return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
def bmean(x): x = np.asarray(x); return ci([rng.choice(x, len(x)).mean() for _ in range(B)])
def bdiff(x, y): x, y = np.asarray(x), np.asarray(y); return ci([rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(B)])


def run_pair(dom, a, b, null):
    X = OBS[dom]; sel = dflt = 0; P, Y = [], []; r = np.random.default_rng(0)
    for k in range(5):
        tr, te = FOLD != k, FOLD == k
        use_b = b[tr].mean() > a[tr].mean(); dis = tr & (a ^ b); y = b[dis].astype(int)
        if null: y = r.permutation(y)
        d = np.where(use_b, b[te], a[te]); dflt += d.sum()
        if dis.sum() < 20 or y.min() == y.max(): sel += d.sum(); continue
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20, random_state=0).fit(X[dis], y)
        p = clf.predict_proba(X[te])[:, 1]; sel += np.where(p > 0.5, b[te], a[te]).sum()
        dt = (a ^ b)[te]; P.append(p[dt]); Y.append(b[te][dt].astype(int))
    P, Y = np.concatenate(P), np.concatenate(Y)
    return dict(E=100 * (sel - dflt) / 1000, SRsel=100 * sel / 1000, G=100 * ((a | b).mean() - max(a.mean(), b.mean())),
                auc=float(roc_auc_score(Y, P)) if Y.min() != Y.max() else np.nan)


L = ['# 无过程 + 有过程奖励的互补性（pn_residual；自动生成表）', '',
     '专家：Hard 成功率 ≥ 10% 的 pn_residual 专家。无过程级在 direct 结构下学不会（Hard 为 0），所以只有 pn_residual 可比。',
     '族：OP = 一个无过程（O00/O01）+ 一个有过程（P01–P04），不同种子；OP-L = 同种子。对照：PP-S（有过程同级换种子）、PP-LS（有过程换级换种子）、OO-S、OO-LS。', '']
res = {}
for dom in DOMS:
    K = sorted(k for k in V if k[0] == dom); pairs = []
    for a, b in itertools.combinations(K, 2):
        f = fam(a, b)
        if f:
            if f.startswith('OP') and a[1] in PL: a, b = b, a          # a = outcome-only member
            pairs.append((f, a, b))
    rho = {(a, b): tetra(V[a], V[b]) for _, a, b in pairs}
    G0 = {(a, b): 100 * ((V[a] | V[b]).mean() - max(V[a].mean(), V[b].mean())) for _, a, b in pairs}
    U = {(a, b): 100 * (V[a] | V[b]).mean() for _, a, b in pairs}
    # ---- 1 families
    L += [f'## {dom}', '', f'### 1 配对族（括号内为配对重抽样 95%CI）', '',
          '| 族 | 对数 | 平均 SR a / b | 四分相关 ρ | ρ − PP-S | 并集增益 G0 | G0 − PP-S | 平均并集 |', '|---|---:|---|---|---|---|---|---:|']
    base = [p for p in pairs if p[0] == 'PP-S']
    for g in ('OP-LS', 'OP-L', 'PP-S', 'PP-LS', 'PP-L', 'OO-S', 'OO-LS', 'OO-L'):
        P_ = [p for p in pairs if p[0] == g]
        if not P_: continue
        r_ = [rho[(a, b)] for _, a, b in P_]; g_ = [G0[(a, b)] for _, a, b in P_]
        rb = [rho[(a, b)] for _, a, b in base]; gb = [G0[(a, b)] for _, a, b in base]
        sa = np.mean([100 * V[a].mean() for _, a, b in P_]); sb = np.mean([100 * V[b].mean() for _, a, b in P_])
        dr = '—' if g == 'PP-S' else f"{np.mean(r_) - np.mean(rb):+.3f} {tuple(round(x, 3) for x in bdiff(r_, rb))}"
        dg = '—' if g == 'PP-S' else f"{np.mean(g_) - np.mean(gb):+.2f} {tuple(round(x, 2) for x in bdiff(g_, gb))}"
        L.append(f"| {g} | {len(P_)} | {sa:.1f} / {sb:.1f} | {np.mean(r_):.3f} {tuple(round(x, 3) for x in bmean(r_))} | {dr} | "
                 f"{np.mean(g_):+.2f} | {dg} | {np.mean([U[(a, b)] for _, a, b in P_]):.1f} |")
    # ---- 2 level matrix
    L += ['', '### 2 级别矩阵（OP-LS 对的平均四分相关 ρ / 平均并集增益 G0 / 平均并集 SR）', '',
          '| 无过程级 \\ 有过程级 | ' + ' | '.join(PL) + ' |', '|---|' + '---|' * len(PL)]
    for o in OL:
        cells = []
        for p in PL:
            P_ = [(a, b) for f, a, b in pairs if f == 'OP-LS' and a[1] == o and b[1] == p]
            cells.append('—' if not P_ else f"{np.mean([rho[x] for x in P_]):.2f} / {np.mean([G0[x] for x in P_]):+.1f} / {np.mean([U[x] for x in P_]):.1f}（{len(P_)}）")
        L.append(f'| {o} | ' + ' | '.join(cells) + ' |')
    L.append('| PP-S 对照（同级换种子） | ' + ' | '.join(
        (lambda P_: '—' if not P_ else f"{np.mean([rho[x] for x in P_]):.2f} / {np.mean([G0[x] for x in P_]):+.1f} / {np.mean([U[x] for x in P_]):.1f}（{len(P_)}）")(
            [(a, b) for f, a, b in pairs if f == 'PP-S' and a[1] == p]) for p in PL) + ' |')
    # ---- 3 disagreement mechanism (OP-LS pairs)
    OP = [(a, b) for f, a, b in pairs if f == 'OP-LS']
    owin = np.zeros(1000); pwin = np.zeros(1000); pfail_on_owin = {m: 0 for m in FAILS}; ofail_on_pwin = {m: 0 for m in FAILS}
    st_o, st_p, st_o_all, st_p_all = [], [], [], []
    for a, b in OP:
        ow = V[a] & ~V[b]; pw = V[b] & ~V[a]; owin += ow; pwin += pw
        for m in FAILS: pfail_on_owin[m] += int((FL[b][ow] == m).sum()); ofail_on_pwin[m] += int((FL[a][pw] == m).sum())
        both = V[a] & V[b]; st_o.append(STP[a][both].mean()); st_p.append(STP[b][both].mean())
    no, np_ = sum(pfail_on_owin.values()), sum(ofail_on_pwin.values())
    L += ['', '### 3 分歧案例的机理（OP-LS 对汇总）', '',
          f'- 只有无过程专家成功的案例：平均每对 {owin.sum() / len(OP):.1f} 个；这些案例上有过程专家的失败方式：' +
          '，'.join(f"{FN[m]} {100 * v / max(no, 1):.1f}%" for m, v in pfail_on_owin.items()),
          f'- 只有有过程专家成功的案例：平均每对 {pwin.sum() / len(OP):.1f} 个；这些案例上无过程专家的失败方式：' +
          '，'.join(f"{FN[m]} {100 * v / max(np_, 1):.1f}%" for m, v in ofail_on_pwin.items()),
          f'- 两者都成功的案例上平均步数：无过程 {np.mean(st_o):.0f}，有过程 {np.mean(st_p):.0f}（差 {np.mean(st_o) - np.mean(st_p):+.0f}）', '']
    # single-expert termination profile by group
    L += ['| 组 | 专家数 | 到达 | 被捕 | 越界 | 坠地 | 超时 | 成功平均步数 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for nm, lv in (('无过程', OL), ('有过程', PL)):
        ks = [k for k in K if k[1] in lv]
        L.append(f'| {nm} | {len(ks)} | {100 * np.mean([V[k].mean() for k in ks]):.1f} | ' +
                 ' | '.join(f"{100 * np.mean([(FL[k] == m).mean() for k in ks]):.1f}" for m in FAILS) +
                 f" | {np.mean([STP[k][V[k]].mean() for k in ks]):.0f} |")
    # geometry: which cases favour O vs P (case-level win share among disagreements)
    share = np.where(owin + pwin > 0, owin / np.maximum(owin + pwin, 1), np.nan); m_ = ~np.isnan(share)
    feats = [('难度', GEO[dom][:, 0]), ('偏航 yaw', GEO[dom][:, 1]), ('|yaw|', np.abs(GEO[dom][:, 1])), ('px', GEO[dom][:, 2]), ('gx', GEO[dom][:, 3]),
             ('逃逸者初始 y', EPOS[dom][:, 1]), ('逃逸者初始 z', EPOS[dom][:, 2]), ('|初始 y|', np.abs(EPOS[dom][:, 1])), ('|初始 z|', np.abs(EPOS[dom][:, 2]))]
    def spear(x, y):
        rk = lambda v: np.argsort(np.argsort(v)).astype(float); return float(np.corrcoef(rk(x), rk(y))[0, 1])
    L += ['', f'案例层面：在有分歧的案例上，“无过程专家胜出的比例”与案例特征的 Spearman 相关（{int(m_.sum())} 个案例有分歧；正值表示该特征越大越利于无过程）', '',
          '| 特征 | Spearman | 置换检验 95% 范围 |', '|---|---:|---|']
    for nm, x in feats:
        s = spear(x[m_], share[m_]); nulls = [spear(x[m_], rng.permutation(share[m_])) for _ in range(500)]
        L.append(f'| {nm} | {s:+.3f} | [{np.percentile(nulls, 2.5):+.3f}, {np.percentile(nulls, 97.5):+.3f}] |')
    # handedness: SR on initial y>0 minus y<0, per expert
    yp = EPOS[dom][:, 1] > 0
    L += ['', '偏侧（逃逸者初始 y>0 与 y<0 两类案例的成功率差，点；每个专家一个值）', '', '| 组 | 专家数 | 平均偏侧 | 平均 |偏侧| |', '|---|---:|---:|---:|']
    hand = {k: 100 * (V[k][yp].mean() - V[k][~yp].mean()) for k in K}
    for nm, lv in (('无过程', OL), ('有过程', PL)):
        h = [hand[k] for k in K if k[1] in lv]; L.append(f'| {nm} | {len(h)} | {np.mean(h):+.1f} | {np.mean(np.abs(h)):.1f} |')
    hd = {g: [abs(hand[a] - hand[b]) for f, a, b in pairs if f == g] for g in ('OP-LS', 'PP-S', 'PP-LS', 'OO-S')}
    L.append('')
    L.append('配对的偏侧差 |偏侧a − 偏侧b|：' + '；'.join(f"{g} {np.mean(v):.1f}" for g, v in hd.items() if v))
    # ---- 4 exploitability
    jobs = [(f, a, b, nl) for f, a, b in pairs if f in ('OP-LS', 'PP-S', 'PP-LS', 'OO-S') for nl in (False, True)]
    out = Parallel(n_jobs=12)(delayed(run_pair)(dom, V[a], V[b], nl) for f, a, b, nl in jobs)
    R = {}
    for (f, a, b, nl), r in zip(jobs, out): R.setdefault((f, nl), []).append(r)
    L += ['', '### 4 可利用性：t=0 观测选专家（5 折交叉验证，GBM；E = 选择器成功率 − 较好者成功率，点）', '',
          '| 族 | 对数 | oracle G0 | 可利用 E | E 95%CI | 兑现率 ΣE/ΣG | 分歧 AUC | 打乱标签 E | 打乱标签 AUC | 选择器平均 SR |', '|---|---:|---:|---:|---|---:|---:|---:|---:|---:|']
    for g in ('OP-LS', 'PP-S', 'PP-LS', 'OO-S'):
        r = R.get((g, False)); rn = R.get((g, True))
        if not r: continue
        E = [x['E'] for x in r]; G = [x['G'] for x in r]
        L.append(f"| {g} | {len(r)} | {np.mean(G):+.2f} | {np.mean(E):+.2f} | {tuple(round(x, 2) for x in bmean(E))} | {100 * sum(E) / sum(G):.0f}% | "
                 f"{np.nanmean([x['auc'] for x in r]):.3f} | {np.mean([x['E'] for x in rn]):+.2f} | {np.nanmean([x['auc'] for x in rn]):.3f} | {np.mean([x['SRsel'] for x in r]):.1f} |")
    Eop = [x['E'] for x in R[('OP-LS', False)]]
    for g in ('PP-S', 'PP-LS'):
        Eg = [x['E'] for x in R[(g, False)]]
        L.append(f"\nOP-LS 与 {g} 的 E 差：{np.mean(Eop) - np.mean(Eg):+.2f} {tuple(round(x, 2) for x in bdiff(Eop, Eg))}")
    res[dom] = {f'{f}|{"null" if nl else "real"}': v for (f, nl), v in R.items()}
    L.append('')
open(PREF + '.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
json.dump(res, open(PREF + '.json', 'w'), indent=1)
print('\n'.join(L))
