import json, statistics as st, collections, math
import glob
R, E, F = {}, {}, {}
for f in sorted(glob.glob('pack_*.json')):  # one pack per host; a finished job must come from exactly one host
    d = json.load(open(f, encoding='utf-8'))
    for tgt, k in ((R, 'runs'), (E, 'evals'), (F, 'offline')):
        dup = set(tgt) & set(d[k]); assert not dup, (f, k, sorted(dup)[:5]); tgt.update(d[k])
PD = [(a, d) for a in ('ppo', 'sac', 'td3') for d in ('3d', 'aero')]
f1 = lambda x: f'{x:.1f}'
def ms(v): return '—' if not v else (f'{st.mean(v):.1f}±{st.stdev(v):.1f}' if len(v) > 1 else f1(v[0])) + (f'({len(v)})' if len(v) < 3 else '')
def tab(h, rows):
    print('| ' + ' | '.join(h) + ' |'); print('|' + '---|' * len(h))
    for r in rows: print('| ' + ' | '.join(map(str, r)) + ' |')
    print()
H = ['方法'] + [f'{a.upper()} {d}' for a, d in PD]
print('flips nonzero:', [k for k, v in R.items() if any((v['flips'] or {}).values())], 'cases!=1000:', [k for k, v in R.items() if v['cases'] != 1000])
print('\n## main per seed'); rows = []
for a, d in PD:
    for v in ('meta', 'value', 'novalue'):
        x = [R.get(f'{a}_{d}_{v}_s{s}') for s in range(3)]; g = [y['gate'] / 10 for y in x if y]
        r0 = x[0]; rows.append([f'{a} {d}', v, *[f1(y['gate'] / 10) if y else '—' for y in x], ms(g), max(r0['O'], r0['P']) / 10, r0['oracle'] / 10,
                                f1(st.mean(g) - max(r0['O'], r0['P']) / 10), '/'.join(f"{y['sel']/1e6:.0f}" for y in x if y), '/'.join(str(y['dev']) for y in x if y), '/'.join(f"{y['sw']:.0f}" for y in x if y)])
tab(['底层', '输入', 's0', 's1', 's2', '均值±SD', '强专家', 'oracle', '净增', '选点M', 'dev', '切换'], rows)
def cell(suite, tag, a, d, c, seeds=(0,)):
    o = []
    for s in seeds:
        e = E.get(f'{a}_{d}_meta_s{s}/{suite}_{tag}')
        if e and c in e: o.append(100 * e[c]['s'] / e[c]['n'])
    return o
print('## Hard all methods'); rows = []
for n, t in (('fixed O01', 'fixed0'), ('fixed P04', 'fixed1'), ('PN', 'pn'), ('blend0.5', 'blend05')): rows.append([n] + [ms(cell('opponents', t, a, d, 'O0')).replace('(1)', '') for a, d in PD])
for k in ('bc', 'tree', 'mc1', 'mcvote', 'mcboot'): rows.append([k] + [ms(cell('hard', k, a, d, 'hard', range(3))) for a, d in PD])
for v in ('meta', 'value', 'novalue', 'state', 'h1', 'h10', 'wide512', 'noisy', 'longgae', 'rhybrid', 'rneutral', 'softmoe', 'duration', 'dqn', 'bcppo'):
    rows.append([v] + [ms([R[f'{a}_{d}_{v}_s{s}']['gate'] / 10 for s in range(3) if f'{a}_{d}_{v}_s{s}' in R]) for a, d in PD])
rows.append(['meta hold'] + [ms(cell('hold', 'gate', a, d, 'hard', range(3))) for a, d in PD])
rows.append(['oracle'] + [R[f'{a}_{d}_meta_s0']['oracle'] / 10 for a, d in PD]); tab(H, rows)
print('## paired ablation s0 minus meta s0'); rows = []
for v in ('state', 'h1', 'h10', 'wide512', 'noisy'):
    rows.append([v] + [(f"{(R[f'{a}_{d}_{v}_s0']['gate']-R[f'{a}_{d}_meta_s0']['gate'])/10:+.1f}" if f'{a}_{d}_{v}_s0' in R else '—') for a, d in PD])
tab(H, rows)
print('## C16 16-cell mean'); C = [f'C{i:02d}' for i in range(16)]; rows = []
def c16(tag, a, d, s, v='meta'):
    e = E.get(f'{a}_{d}_{v}_s{s}/c16_{tag}'); return [100 * e[c]['s'] / e[c]['n'] for c in C] if e else None
for n, t, sd in (('fixed O01', 'fixed0', [0]), ('fixed P04', 'fixed1', [0]), ('PN', 'pn', [0]), ('blend', 'blend05', [0]), ('bc', 'bc', range(3)), ('tree', 'tree', range(3)), ('mc1', 'mc1', range(3)), ('mcvote', 'mcvote', range(3)), ('mcboot', 'mcboot', range(3)), ('meta', 'gate', range(3))):
    rows.append([n] + [ms([st.mean(x) for s in sd if (x := c16(t, a, d, s))]).replace('(1)', '') for a, d in PD])
tab(H, rows)
print('## C16 meta mean vs fixed per cell');
for a, d in PD:
    L = [c16('gate', a, d, s) for s in range(3)]; g = [st.mean(z) for z in zip(*[x for x in L if x])]; o, p, b = c16('fixed0', a, d, 0), c16('fixed1', a, d, 0), c16('blend05', a, d, 0)
    print(a, d, 'gate', [round(x, 1) for x in g]); print('   best-fixed', [round(max(x, y), 1) for x, y in zip(o, p)], 'gate>=best fixed:', sum(x >= max(y, z) for x, y, z in zip(g, o, p)), 'gate>blend', sum(x > y for x, y in zip(g, b)))
print('\n## noise'); rows = []
for n, t, sd in (('O01', 'fixed0', [0]), ('P04', 'fixed1', [0]), ('PN', 'pn', [0]), ('blend', 'blend05', [0]), ('meta', 'gate', range(3))):
    for lv in ('N0', 'N1', 'N2', 'N3'): rows.append([f'{n} {lv}'] + [ms(cell('noise', t, a, d, lv, sd)).replace('(1)', '') for a, d in PD])
tab(H, rows)
print('## opponents (best fixed / blend0.5 / meta mean)'); OP = list(E['ppo_3d_meta_s0/opponents_fixed0']); rows = []
for c in OP:
    rows.append([c] + [f"{max(cell('opponents','fixed0',a,d,c)[0], cell('opponents','fixed1',a,d,c)[0]):.1f} / {cell('opponents','blend05',a,d,c)[0]:.1f} / {st.mean(cell('opponents','gate',a,d,c,range(3))):.1f}" for a, d in PD])
tab(['配置'] + H[1:], rows)
print('## flags O0,O3 fixed/gate')
for a, d in PD:
    for t in ('fixed0', 'fixed1', 'gate'): e = E[f'{a}_{d}_meta_s0/opponents_{t}']; print(a, d, t, 'O0', e['O0']['flags'], 'O3', e['O3']['flags'])
print('## offline fit'); [print(k, {q: round(z, 3) for q, z in v.items()}) for k, v in F.items()]
w = [v['wall'] / 3600 for k, v in R.items() if v['wall'] and not (k.endswith('_s0') and k.split('_')[0] in ('ppo', 'td3') and k.split('_')[2] in ('meta', 'value', 'novalue'))]; print('train wall h mean', st.mean(w), 'max', max(w), len(w))
