"""Checkpoint (within-run) complementarity vs seed / reward complementarity.

Inputs : vectors/<host>.json (checkpoint Hard vectors gathered per host), ../nov_s0_hard_vectors.json
Outputs: result_ckpt.json and a markdown table block printed to stdout.
Gain(X,Y) = P(X or Y) - max(SR_X, SR_Y) on the 1000 Hard cases of one domain; phi = case-level correlation.
R05 is excluded everywhere.
Partner rules for "selected + one checkpoint of the same run" use no Hard information except the oracle bound.
"""
import glob, itertools, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20261219)
B = int(os.environ.get('BOOT', 300))
pat = re.compile(r'^(3d|aero)_(R\d\d)_(direct|pn_residual)_s(\d)$')
CK = {}; SEL = {}; SELSTEP = {}; EASY = {}
for f in sorted(glob.glob(os.path.join(HERE, 'vectors', '*.json'))):
    d = json.load(open(f))
    for k, v in d['vectors'].items():
        eid, st = k.split('@'); m = pat.match(eid)
        if m and m[2] != 'R05' and v['n'] == 1000:
            CK.setdefault((m[1], m[2], m[3], int(m[4])), {})[int(st)] = np.array([c == '1' for c in v['v']])
    for eid, s in d['selected'].items():
        m = pat.match(eid)
        if m and m[2] != 'R05' and s['v']:
            key = (m[1], m[2], m[3], int(m[4])); SEL[key] = np.array([c == '1' for c in s['v']])
            SELSTEP[key] = s['step']; EASY[key] = {int(a): b for a, b in s.get('easy', {}).items()}
nov = json.load(open(os.path.join(HERE, '..', 'nov_s0_hard_vectors.json')))
for e, v in nov.items():
    dom, r, *s = e.split('_'); key = (dom, r, '_'.join(s), 0)
    if r != 'R05': SEL.setdefault(key, np.array([c == '1' for c in v]))
STEPS = sorted({s for v in CK.values() for s in v})
print(f'runs with checkpoints: {len(CK)}; selected vectors: {len(SEL)}; steps: {[s // 10**6 for s in STEPS]}', file=sys.stderr)

# ---- vector store for vectorised bootstrap
VEC = []; IDX = {}
def vid(tag, arr):
    if tag not in IDX: IDX[tag] = len(VEC); VEC.append(arr)
    return IDX[tag]
for k, a in SEL.items(): vid(('sel',) + k, a)
for k, d in CK.items():
    for s, a in d.items(): vid(('ck',) + k + (s,), a)
M = np.array(VEC)  # n x 1000 bool


def _gains(P, cols):
    i, j = P[:, 0], P[:, 1]
    Mi, Mj = M[i][:, cols], M[j][:, cols]
    si, sj = Mi.mean(1), Mj.mean(1)
    return (Mi | Mj).mean(1) - np.maximum(si, sj), np.maximum(si, sj), np.abs(si - sj)


def _weights(P, w):
    c1, c2 = P[:, 2], P[:, 3]
    return np.where(c1 == c2, w[c1], w[c1] * w[c2]).astype(float)


def _draw(ncell):
    """two-level bootstrap draw: cases with replacement + (reward, structure) cells with replacement"""
    return rng.integers(0, 1000, 1000), np.bincount(rng.integers(0, ncell, ncell), minlength=ncell)


def fam_stats(pairs, ncell=None, boot=True):
    if not pairs: return None
    P = np.array(pairs)
    g, mx, _ = _gains(P, slice(None))
    a, b = M[P[:, 0]].astype(float), M[P[:, 1]].astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        phi = ((a * b).mean(1) - a.mean(1) * b.mean(1)) / (a.std(1) * b.std(1))
    out = dict(n=len(pairs), gain=100 * g.mean(), maxsr=100 * mx.mean(), phi=float(np.nanmean(phi)),
               disagree=100 * float((a != b).mean()))
    if boot and ncell:
        bs = []
        for _ in range(B):
            cols, w = _draw(ncell); wt = _weights(P, w)
            if wt.sum() > 0: bs.append((wt * _gains(P, cols)[0]).sum() / wt.sum())
        out['ci'] = [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
    return out


def compare(p1, p2, ncell):
    """family p1 minus family p2: raw mean difference and level-adjusted difference
    (OLS gain ~ 1 + is_p1 + maxSR + |SR gap|), both with two-level bootstrap CIs."""
    P1, P2 = np.array(p1), np.array(p2); P = np.vstack([P1, P2]); d = np.r_[np.ones(len(P1)), np.zeros(len(P2))]
    def est(cols, w):
        g, mx, gap = _gains(P, cols); wt = _weights(P, w) if w is not None else np.ones(len(P))
        m1, m2 = wt[d == 1].sum(), wt[d == 0].sum()
        if m1 == 0 or m2 == 0: return None
        raw = (wt * g)[d == 1].sum() / m1 - (wt * g)[d == 0].sum() / m2
        X = np.c_[np.ones(len(P)), d, mx, gap]; sw = np.sqrt(wt)
        beta = np.linalg.lstsq(X * sw[:, None], g * sw, rcond=None)[0]
        return raw, beta[1]
    r0, a0 = est(slice(None), None); bs = []
    for _ in range(B):
        cols, w = _draw(ncell); e = est(cols, w)
        if e: bs.append(e)
    bs = np.array(bs) * 100
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return dict(raw=100 * r0, raw_ci=ci(bs[:, 0]), adj=100 * a0, adj_ci=ci(bs[:, 1]), n1=len(P1), n2=len(P2))


R = {}
for dom in ['3d', 'aero']:
    res = R.setdefault(dom, {})
    cells = sorted({(k[1], k[2]) for k in list(SEL) + list(CK) if k[0] == dom}); C = {c: n for n, c in enumerate(cells)}; NC = len(cells)
    cid = lambda k: C[(k[1], k[2])]
    sel_ = lambda k: IDX[('sel',) + k]; ck_ = lambda k, s: IDX[('ck',) + k + (s,)]
    sk = [k for k in SEL if k[0] == dom]
    # selected-vs-selected families
    S = [(sel_(a), sel_(b), cid(a), cid(b)) for a, b in itertools.combinations(sk, 2) if a[1] == b[1] and a[2] == b[2] and a[3] != b[3]]
    Rw = [(sel_(a), sel_(b), cid(a), cid(b)) for a, b in itertools.combinations(sk, 2) if a[1] != b[1] and a[2] == b[2] and a[3] == b[3]]
    res['seed_sel'] = fam_stats(S, NC); res['reward_sel'] = fam_stats(Rw, NC)
    # selected + one checkpoint of the same run, by partner rule
    rules = {'endpoint': [], 'easy_far': [], 'all_others': [], 'oracle_best': []}
    for k in [k for k in CK if k[0] == dom and k in SEL and k in SELSTEP]:
        ss = SELSTEP[k]; d = CK[k]; si = sel_(k); c = cid(k)
        others = [s for s in d if s != ss]
        if not others: continue
        ep = max(d) if max(d) != ss else sorted(d)[-2]
        rules['endpoint'].append((si, ck_(k, ep), c, c))
        far = [s for s in others if abs(s - ss) >= 10_000_000 and s in EASY.get(k, {})]
        if far:
            best = sorted(far, key=lambda s: (-EASY[k][s], s))[0]
            rules['easy_far'].append((si, ck_(k, best), c, c))
        for s in others: rules['all_others'].append((si, ck_(k, s), c, c))
        gains = [((M[si] | d[s]).mean() - max(M[si].mean(), d[s].mean()), s) for s in others]
        rules['oracle_best'].append((si, ck_(k, max(gains)[1]), c, c))
    for name, pairs in rules.items(): res['ckpt_' + name] = fam_stats(pairs, NC, boot=name != 'all_others')
    for name in ['endpoint', 'easy_far']:
        if rules[name] and S: res[f'ckpt_{name}_vs_seed'] = compare(rules[name], S, NC)
    if Rw and S: res['reward_vs_seed_sel'] = compare(Rw, S, NC)
    # within-run checkpoint pairs by separation
    sep = {}
    for k in [k for k in CK if k[0] == dom]:
        d = CK[k]
        for a, b in itertools.combinations(sorted(d), 2):
            sep.setdefault((b - a) // 10**6, []).append((ck_(k, a), ck_(k, b), cid(k), cid(k)))
    res['ckpt_by_separation_M'] = {str(s): fam_stats(p, NC, boot=False) for s, p in sorted(sep.items())}
    # matched-step dynamics: seed pairs and reward pairs at the same training step
    dyn = {}
    for st in STEPS:
        ks = [k for k in CK if k[0] == dom and st in CK[k]]
        if not ks: continue
        Sp = [(ck_(a, st), ck_(b, st), cid(a), cid(b)) for a, b in itertools.combinations(ks, 2) if a[1] == b[1] and a[2] == b[2] and a[3] != b[3]]
        Rp = [(ck_(a, st), ck_(b, st), cid(a), cid(b)) for a, b in itertools.combinations(ks, 2) if a[1] != b[1] and a[2] == b[2] and a[3] == b[3]]
        row = dict(n_runs=len(ks), sr=100 * float(np.mean([CK[k][st].mean() for k in ks])),
                   seed=fam_stats(Sp, NC, boot=False), reward=fam_stats(Rp, NC, boot=False))
        if Sp and Rp: row['reward_vs_seed'] = compare(Rp, Sp, NC)
        dyn[str(st // 10**6)] = row
    res['matched_step'] = dyn
    # churn: consecutive checkpoints (5M apart) within a run
    ch = {}
    for k in [k for k in CK if k[0] == dom]:
        ss = sorted(CK[k])
        for a, b in zip(ss, ss[1:]):
            if b - a == 5_000_000: ch.setdefault(str(b // 10**6), []).append(float((CK[k][a] != CK[k][b]).mean()) * 100)
    res['churn_consecutive'] = {s: dict(n=len(v), disagree=float(np.mean(v))) for s, v in sorted(ch.items(), key=lambda x: int(x[0]))}
    # consistency: selected vector == checkpoint vector at the selected step
    cons = [bool((SEL[k] == CK[k][SELSTEP[k]]).all()) for k in CK if k[0] == dom and k in SELSTEP and SELSTEP[k] in CK[k]]
    res['consistency_selected_eq_ckpt'] = [int(sum(cons)), len(cons)]
    res['n_runs_with_ckpt'] = len([k for k in CK if k[0] == dom]); res['n_cells'] = NC

json.dump(R, open(os.path.join(HERE, 'result_ckpt.json'), 'w'), indent=1, ensure_ascii=False)


def f(s, key='gain'):
    if not s: return '—'
    ci = f" [{s['ci'][0]:+.1f}, {s['ci'][1]:+.1f}]" if 'ci' in s else ''
    return f"{s[key]:+.1f}{ci}"


def fc(c):
    return f"raw {c['raw']:+.2f} [{c['raw_ci'][0]:+.2f}, {c['raw_ci'][1]:+.2f}]; level-adj {c['adj']:+.2f} [{c['adj_ci'][0]:+.2f}, {c['adj_ci'][1]:+.2f}]"


for dom in R:
    r = R[dom]
    print(f"\n### {dom}  (runs with checkpoints {r['n_runs_with_ckpt']}, cells {r['n_cells']}; selected==ckpt {r['consistency_selected_eq_ckpt']})\n")
    print('| family | pairs | gain (pt) [95% CI] | mean max SR | phi | disagree % |\n|---|---:|---:|---:|---:|---:|')
    for name in ['seed_sel', 'reward_sel', 'ckpt_endpoint', 'ckpt_easy_far', 'ckpt_all_others', 'ckpt_oracle_best']:
        s = r.get(name)
        if s: print(f"| {name} | {s['n']} | {f(s)} | {s['maxsr']:.1f} | {s['phi']:.2f} | {s['disagree']:.1f} |")
    print()
    for name in ['ckpt_endpoint_vs_seed', 'ckpt_easy_far_vs_seed', 'reward_vs_seed_sel']:
        if name in r: print(f"- {name}: {fc(r[name])}")
    print('\n| separation M | pairs | gain | max SR | phi |\n|---:|---:|---:|---:|---:|')
    for s, v in r['ckpt_by_separation_M'].items():
        if v: print(f"| {s} | {v['n']} | {v['gain']:+.1f} | {v['maxsr']:.1f} | {v['phi']:.2f} |")
    print('\n| step M | runs | mean SR | seed gain | seed phi | reward gain | reward phi | reward-seed raw [CI] | level-adj [CI] |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for st, v in r['matched_step'].items():
        c = v.get('reward_vs_seed'); sd, rw = v['seed'], v['reward']
        cr = f"{c['raw']:+.2f} [{c['raw_ci'][0]:+.2f}, {c['raw_ci'][1]:+.2f}]" if c else '—'
        ca = f"{c['adj']:+.2f} [{c['adj_ci'][0]:+.2f}, {c['adj_ci'][1]:+.2f}]" if c else '—'
        print(f"| {st} | {v['n_runs']} | {v['sr']:.1f} | {f(sd)} | {sd['phi'] if sd else float('nan'):.2f} | {f(rw)} | {rw['phi'] if rw else float('nan'):.2f} | {cr} | {ca} |")
    print('\n| step M | consecutive-ckpt disagree % |\n|---:|---:|')
    for st, v in r['churn_consecutive'].items(): print(f"| {st} | {v['disagree']:.1f} (n={v['n']}) |")
