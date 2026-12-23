"""Curriculum results: pure (direct) experts trained with the goal-radius curriculum vs the original ladder runs,
and O+P complementarity in pure. Usage: python analyze_cur.py <pulled_dir> <ladder_raw_dir>"""
import collections, csv, glob, itertools, json, os, re, sys
import numpy as np
PD, RAW = sys.argv[1], sys.argv[2]
pat = re.compile(r'^(3d|aero)_([OP]\d\d)_(direct|pn_residual)_s(\d)$')
FL = ('goal', 'caught', 'timeout', 'crash', 'oob')


def load_cur(algo):
    out = {}
    for f in sorted(glob.glob(f'{PD}/eval/{algo}/*.json')):
        d = json.load(open(f)); rec = sorted(d['records'], key=lambda r: r['case_id']); assert len(rec) == 1000
        m = pat.match(os.path.basename(f)[:-5]); k = (m[1], m[2], m[3], int(m[4]))
        out[k] = dict(v=np.array([r['success'] == 1 for r in rec]), flag=[r['flag'] for r in rec],
                      sha=d['cases_sha256'], ids=[r['case_id'] for r in rec], run=f'{PD}/runs/{algo}/{os.path.basename(f)[:-5]}')
    return out


C = {**{('C',) + k: v for k, v in load_cur('PPOC').items()}, **{('C',) + k: v for k, v in load_cur('PPOC2').items()}}
L = {}
for f in glob.glob(f'{RAW}/*.json'):
    for e, r in json.load(open(f))['eval'].items():
        m = pat.match(e)
        if m: L[('L', m[1], m[2], m[3], int(m[4]))] = dict(v=np.array([c == '1' for c in r['v']]), flag=r['flag'])
V = {**C, **L}
sr = lambda k: 100 * V[k]['v'].mean()
nm = lambda k: f'{k[2]} s{k[4]}' + ('（课程）' if k[0] == 'C' else '')
# the curriculum and ladder Hard evals must be on the same cases in the same order
shas = {v['sha'] for v in C.values()}; print(f'<!-- curriculum cases_sha256: {len(shas)} distinct per domain pair -->')


def kappa1(run):
    p = f'{run}/curriculum.csv'
    if not os.path.exists(p): return None
    for r in csv.DictReader(open(p)):
        if float(r['level']) >= 1: return int(r['physical_steps'])
    return None


def val(run):
    rows = list(csv.DictReader(open(f'{run}/validation.csv'))); last = rows[-1]
    sel = int(last['selected_steps']); best = max(int(r['successes']) for r in rows)
    return sel, best, [int(r['successes']) for r in rows if int(r['physical_steps']) % 5000000 == 0]


print('## 1 每个 pure 专家：课程 vs 原阶梯（Hard 1000 案例）\n')
print('| 域 | 奖励 | 种子 | κ=1 时步数 | Easy 选中步数 | Easy 选中 /256 | Hard SR（课程） | Hard SR（原阶梯） | 课程 Hard 结局：到达/被抓/超时/坠毁/出界 |')
print('|---|---|---|---:|---:|---:|---:|---:|---|')
for k in sorted(C, key=lambda k: (k[1], k[2], k[4])):
    sel, best, _ = val(C[k]['run']); k1 = kappa1(C[k]['run']); c = collections.Counter(C[k]['flag'])
    lk = ('L',) + k[1:]
    print(f'| {k[1]} | {k[2]} | s{k[4]} | {k1/1e6:.2f}M | {sel/1e6:.0f}M | {best} | {sr(k):.1f} | '
          f'{sr(lk):.1f} | ' + '/'.join(str(c.get(x, 0)) for x in FL) + ' |' if lk in V else ' — |')

print('\n## 2 三个种子平均（Hard SR）\n')
print('| 域 | 奖励 | 课程 pure | 原阶梯 pure | 原阶梯 residual |\n|---|---|---|---|---|')
for dom in ('3d', 'aero'):
    for rid in ('O00', 'O01', 'P04'):
        def cell(src, st):
            xs = [sr(k) for k in sorted(V) if k[0] == src and k[1] == dom and k[2] == rid and k[3] == st]
            return f'{np.mean(xs):.1f}（' + ' / '.join(f'{x:.1f}' for x in xs) + '）' if xs else '—'
        print(f'| {dom} | {rid} | {cell("C", "direct")} | {cell("L", "direct")} | {cell("L", "pn_residual")} |')


def pairs_table(title, O, P, cond, n=8):
    rows = []
    for a, b in itertools.product(O, P):
        A, B = V[a]['v'], V[b]['v']; u = 100 * (A | B).mean(); hi = max(sr(a), sr(b))
        if cond(sr(a), sr(b), u): rows.append((u - hi, a, b, u, 100 * (A & ~B).mean(), 100 * (B & ~A).mean()))
    rows.sort(key=lambda r: -r[0])
    print(f'\n### {title}（满足条件 {len(rows)} 对）\n')
    if not rows: print('- 没有满足条件的组合'); return rows
    print('| 排名 | 无过程 | SR | 有过程 | SR | 同种子 | oracle | G0 | 只有无过程成功 | 只有有过程成功 |\n|---:|---|---:|---|---:|---|---:|---:|---:|---:|')
    for i, (g, a, b, u, oa, ob) in enumerate(rows[:n], 1):
        print(f'| {i} | {nm(a)} | {sr(a):.1f} | {nm(b)} | {sr(b):.1f} | {"是" if a[4] == b[4] else "否"} | {u:.1f} | {g:+.1f} | {oa:.1f} | {ob:.1f} |')
    return rows


def split_half(O, P, cond):
    ev = np.arange(1000) % 2 == 0; out = []
    def g(a, b, m): A, B = V[a]['v'][m], V[b]['v'][m]; return 100 * ((A | B).mean() - max(A.mean(), B.mean()))
    cand = [(a, b) for a, b in itertools.product(O, P) if cond(sr(a), sr(b), 100 * (V[a]['v'] | V[b]['v']).mean())]
    if not cand: return
    for name, s, t in (('偶数半挑 → 奇数半测', ev, ~ev), ('奇数半挑 → 偶数半测', ~ev, ev)):
        a, b = max(cand, key=lambda p: g(*p, s)); out.append(f'{name}：{nm(a)} + {nm(b)}，{g(a, b, s):+.1f} → {g(a, b, t):+.1f}')
    print('- 分半验证：' + '；'.join(out))


both50 = lambda x, y, u: x > 50 and y > 50
orc50 = lambda x, y, u: u > 50
print('\n## 3 pure 下的无过程 + 有过程互补（同结构、一个无过程一个有过程）')
for dom, cond, cname in (('3d', both50, '两个专家 Hard 都 > 50%'), ('aero', orc50, 'oracle > 50%')):
    O = [k for k in C if k[1] == dom and k[2][0] == 'O']
    Pc = [k for k in C if k[1] == dom and k[2][0] == 'P']
    Pl = [k for k in L if k[1] == dom and k[2][0] == 'P' and k[3] == 'direct']
    print(f'\n#### {dom}（条件：{cname}）')
    pairs_table(f'{dom} 课程无过程 × 课程 P04', O, Pc, cond); split_half(O, Pc, cond)
    pairs_table(f'{dom} 课程无过程 × 原阶梯 P01–P04（训练方式不同）', O, Pl, cond); split_half(O, Pl, cond)
    print(f'\n同种子、O01 + P04：\n\n| 种子 | O01 SR | P04 来源 | P04 SR | oracle | G0 |\n|---|---:|---|---:|---:|---:|')
    for s in range(3):
        a = ('C', dom, 'O01', 'direct', s)
        for src in ('C', 'L'):
            b = (src, dom, 'P04', 'direct', s)
            if a in V and b in V:
                u = 100 * (V[a]['v'] | V[b]['v']).mean()
                print(f'| s{s} | {sr(a):.1f} | {"课程" if src == "C" else "原阶梯"} | {sr(b):.1f} | {u:.1f} | {u - max(sr(a), sr(b)):+.1f} |')

print('\n## 3b pure 各类两专家组合的 G0 对照（不加成功率条件；同种子 = 种子编号相同）\n')
print('| 域 | 组合类型 | 组合数 | G0 最大 | G0 中位数 | G0 平均 | 同种子 G0 平均 | oracle 平均 |\n|---|---|---:|---:|---:|---:|---:|---:|')
for dom in ('3d', 'aero'):
    Oc = [k for k in C if k[1] == dom and k[2][0] == 'O']; Pc = [k for k in C if k[1] == dom and k[2][0] == 'P']
    Pl = [k for k in L if k[1] == dom and k[2][0] == 'P' and k[3] == 'direct']
    P4l = [k for k in Pl if k[2] == 'P04']
    kinds = [('课程无过程 + 课程 P04', list(itertools.product(Oc, Pc))),
             ('课程无过程 + 课程无过程', list(itertools.combinations(Oc, 2))),
             ('课程 P04 + 课程 P04', list(itertools.combinations(Pc, 2))),
             ('课程 P04 + 原阶梯 P04（同奖励，训练方式不同）', list(itertools.product(Pc, P4l))),
             ('课程无过程 + 原阶梯 P01–P04', list(itertools.product(Oc, Pl))),
             ('原阶梯 P04 + 原阶梯 P04', list(itertools.combinations(P4l, 2))),
             ('原阶梯 P01–P04 + 原阶梯 P01–P04', list(itertools.combinations(Pl, 2)))]
    for name, ps in kinds:
        gs, ss, us = [], [], []
        for a, b in ps:
            A, B = V[a]['v'], V[b]['v']; u = 100 * (A | B).mean(); g = u - max(sr(a), sr(b)); gs.append(g); us.append(u)
            if a[4] == b[4]: ss.append(g)
        print(f'| {dom} | {name} | {len(ps)} | {max(gs):+.1f} | {np.median(gs):+.1f} | {np.mean(gs):+.1f} | '
              + (f'{np.mean(ss):+.1f}（{len(ss)} 对）' if ss else '—') + f' | {np.mean(us):.1f} |')

print('\n## 3c 3d pure 放宽为 oracle > 50%（课程无过程 × 课程 P04）')
for dom in ('3d',):
    O = [k for k in C if k[1] == dom and k[2][0] == 'O']; Pc = [k for k in C if k[1] == dom and k[2][0] == 'P']
    pairs_table(f'{dom} 课程无过程 × 课程 P04（oracle > 50%）', O, Pc, orc50); split_half(O, Pc, orc50)

print('\n## 4 residual 同种子 O01 + P04\n')
print('| 域 | 种子 | O01 SR | P04 SR | oracle | G0 |\n|---|---|---:|---:|---:|---:|')
for dom in ('3d', 'aero'):
    for s in range(3):
        a, b = ('L', dom, 'O01', 'pn_residual', s), ('L', dom, 'P04', 'pn_residual', s)
        if a in V and b in V:
            u = 100 * (V[a]['v'] | V[b]['v']).mean()
            print(f'| {dom} | s{s} | {sr(a):.1f} | {sr(b):.1f} | {u:.1f} | {u - max(sr(a), sr(b)):+.1f} |')
for dom, cond, cname in (('3d', both50, '两个专家都 > 50%'), ('aero', orc50, 'oracle > 50%')):
    O = [k for k in L if k[1] == dom and k[2][0] == 'O' and k[3] == 'pn_residual']
    P = [k for k in L if k[1] == dom and k[2][0] == 'P' and k[3] == 'pn_residual']
    pairs_table(f'{dom} residual 全部无过程 × 有过程（{cname}，72 个任务齐全后重算）', O, P, cond, n=5); split_half(O, P, cond)
