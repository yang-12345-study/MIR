"""Full-suite tables (3 gate seeds, paired by seed).  usage: python final_tables.py > final_tables.txt"""
import glob, json, statistics as st, math
R, E = {}, {}
for f in sorted(glob.glob('pack_*.json')):
    d = json.load(open(f, encoding='utf-8'))
    for tgt, k in ((R, 'runs'), (E, 'evals')):
        assert not set(tgt) & set(d[k]); tgt.update(d[k])
PD = [(a, d) for a in ('ppo', 'sac', 'td3') for d in ('3d', 'aero')]; H = ['方法'] + [f'{a.upper()} {d}' for a, d in PD]
C = [f'C{i:02d}' for i in range(16)]
LAB = [('meta', '完整元状态（主SDRL）'), ('value', '观测+动作+价值'), ('novalue', '观测+动作'), ('state', '仅状态'), ('h1', 'H1'), ('h10', 'H10'), ('wide512', '宽度512'), ('noisy', 'N1噪声训练'),
       ('longgae', '长GAE'), ('rhybrid', '高层奖励：混合'), ('rneutral', '高层奖励：环境'), ('softmoe', 'Soft MoE'), ('duration', '专家+持续时间'), ('dqn', '共享Q（DQN）'), ('bcppo', 'BC+PPO')]
FIX = [('fixed0', '固定O01'), ('fixed1', '固定P04'), ('pn', '仅PN'), ('blend05', '固定融合0.5')]; OFF = [('bc', 'BC门控'), ('tree', '教师决策树'), ('mc1', 'MC单评分'), ('mcvote', 'MC投票'), ('mcboot', 'MC Bootstrap')]
def tab(h, rows):
    print('| ' + ' | '.join(h) + ' |\n' + '|' + '---|' * len(h)); [print('| ' + ' | '.join(map(str, r)) + ' |') for r in rows]; print()
def ms(v):
    v = [x for x in v if x is not None]
    return '—' if not v else (f'{st.mean(v):.1f}±{st.stdev(v):.1f}' if len(v) > 1 else f'{v[0]:.1f}') + (f'({len(v)})' if len(v) == 2 else '')
def hard(a, d, v, s): r = R.get(f'{a}_{d}_{v}_s{s}'); return r['gate'] / 10 if r else None
def ev(a, d, v, s, name, c): e = E.get(f'{a}_{d}_{v}_s{s}/{name}'); return 100 * e[c]['s'] / e[c]['n'] if e else None
def c16(a, d, v, s, tag='gate'): e = E.get(f'{a}_{d}_{v}_s{s}/c16_{tag}'); return st.mean(100 * e[c]['s'] / e[c]['n'] for c in C) if e else None
def avg6(f):  # mean over pairs of seed means; only if every pair has 3 seeds
    m = [[f(a, d, s) for s in range(3)] for a, d in PD]; return f'{st.mean(st.mean(x) for x in m):.1f}' if all(None not in x for x in m) else '—'
print('runs', len(R), 'evals', len(E), 'flips', [k for k, v in R.items() if any((v['flips'] or {}).values())], 'bad n', [k for k, v in R.items() if v['cases'] != 1000], '\n')
print('## A Hard 1000'); rows = []
for t, n in FIX: x = [ev(a, d, 'meta', 0, f'opponents_{t}', 'O0') for a, d in PD]; rows.append([n] + [f'{y:.1f}' for y in x] + [f'{st.mean(x):.1f}'])
for t, n in OFF: rows.append([n] + [ms([ev(a, d, 'meta', s, f'hard_{t}', 'hard') for s in range(3)]) for a, d in PD] + [avg6(lambda a, d, s: ev(a, d, 'meta', s, f'hard_{t}', 'hard'))])
for v, n in LAB: rows.append([n] + [ms([hard(a, d, v, s) for s in range(3)]) for a, d in PD] + [avg6(lambda a, d, s: hard(a, d, v, s))])
x = [R[f'{a}_{d}_meta_s0']['oracle'] / 10 for a, d in PD]; rows.append(['oracle'] + x + [f'{st.mean(x):.1f}']); tab(H + ['6对平均'], rows)
T = {5: 2.571}
def paired(f, names, title):
    print(title); rows = []
    for v, n in names:
        c, pm, up = [], [], 0; k = 0
        for a, d in PD:
            D = [f(a, d, v, s) - f(a, d, 'meta', s) for s in range(3) if f(a, d, v, s) is not None and f(a, d, 'meta', s) is not None]
            c.append(f'{st.mean(D):+.1f}' + ('' if len(D) == 3 else f'({len(D)})') if D else '—'); up += sum(z > 0 for z in D); k += len(D)
            if len(D) == 3: pm.append(st.mean(D))
        ci = ''
        if len(pm) == 6: m = st.mean(pm); w = 2.571 * st.stdev(pm) / math.sqrt(6); ci = f'{m:+.1f} [{m-w:+.1f}, {m+w:+.1f}]'
        rows.append([n] + c + [ci or '—', f'{up}/{k}'])
    tab(H + ['6对平均 [95%CI，按底层对]', '高于主SDRL的次数'], rows)
paired(lambda a, d, v, s: hard(a, d, v, s), LAB[1:], '## B Hard：减主SDRL（同种子配对，百分点）')
offf = lambda a, d, v, s: hard(a, d, 'meta', s) if v == 'meta' else ev(a, d, 'meta', 0 if v in dict(FIX) else s, f'opponents_{v}' if v in dict(FIX) else f'hard_{v}', 'O0' if v in dict(FIX) else 'hard')
paired(offf, FIX + OFF, '## B2 Hard：固定/离线基线减主SDRL')
print('## C C16 十六格平均'); rows = []
for t, n in FIX: rows.append([n] + [f"{c16(a, d, 'meta', 0, t):.1f}" for a, d in PD] + [f"{st.mean(c16(a, d, 'meta', 0, t) for a, d in PD):.1f}"])
for t, n in OFF: rows.append([n] + [ms([c16(a, d, 'meta', s, t) for s in range(3)]) for a, d in PD] + [avg6(lambda a, d, s: c16(a, d, 'meta', s, t))])
CV = [z for z in LAB if z[0] in ('meta', 'value', 'novalue', 'state', 'softmoe', 'duration', 'dqn', 'bcppo')]
for v, n in CV: rows.append([n] + [ms([c16(a, d, v, s) for s in range(3)]) for a, d in PD] + [avg6(lambda a, d, s: c16(a, d, v, s))])
tab(H + ['6对平均'], rows)
paired(lambda a, d, v, s: c16(a, d, v, s), CV[1:], '## C2 C16：减主SDRL（同种子配对）')
print('## D 动态 − 首次保持（Hard，百分点）'); rows = []
for v, n in LAB:
    f = lambda a, d, s: None if (hard(a, d, v, s) is None or ev(a, d, v, s, 'hold_gate', 'hard') is None) else hard(a, d, v, s) - ev(a, d, v, s, 'hold_gate', 'hard')
    if any(f(a, d, s) is not None for a, d in PD for s in range(3)): rows.append([n] + [ms([f(a, d, s) for s in range(3)]) for a, d in PD] + [avg6(f)])
tab(H + ['6对平均'], rows)
print('## E 噪声：主SDRL vs N1噪声训练'); rows = []
for v, n in (('meta', '主SDRL'), ('noisy', 'N1噪声训练')):
    for l in ('N0', 'N1', 'N2', 'N3'): rows.append([f'{n} {l}'] + [ms([ev(a, d, v, s, 'noise_gate', l) for s in range(3)]) for a, d in PD] + [avg6(lambda a, d, s: ev(a, d, v, s, 'noise_gate', l))])
tab(H + ['6对平均'], rows)
print('## F 选点与切换'); rows = []
for v, n in LAB:
    x = [R[k] for a, d in PD for s in range(3) if (k := f'{a}_{d}_{v}_s{s}') in R]
    if x: rows.append([n, len(x), f"{min(r['dev'] for r in x)}–{max(r['dev'] for r in x)}", f"{st.median(r['sel'] for r in x)/1e6:.1f}", f"{st.mean(r['sw'] for r in x):.0f}", f"{sum(r['gate'] > max(r['O'], r['P']) for r in x)}/{len(x)}"])
tab(['方法', 'n', '开发集/256', '选点中位M', '平均切换', '高于强专家'], rows)
