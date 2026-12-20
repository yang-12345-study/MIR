"""Figure for the difficulty study: gain / normalized gain / reward-minus-seed vs difficulty band."""
import json, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
D = os.path.dirname(os.path.abspath(__file__)); res = json.load(open(os.path.join(D, 'difficulty_results.json')))
plt.rcParams.update({'font.family': ['Microsoft YaHei', 'SimHei'], 'axes.unicode_minus': False, 'font.size': 10})
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
SER = {'S': ('种子对', '#257de0'), 'R': ('奖励对', '#f47230'), 'A': ('结构对', '#00b894')}
BANDS = ['easy', 'medium', 'hard', 'xhard']; BL = {'easy': 'Easy', 'medium': 'Medium', 'hard': 'Hard', 'xhard': '外推'}
fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), constrained_layout=True)
for r, dom in enumerate(['3d', 'aero']):
    bands = [b for b in BANDS if f'{dom}|{b}' in res]; x = list(range(len(bands)))
    rows = [res[f'{dom}|{b}'] for b in bands]
    xt = [f"{BL[b]}\nSR {rw['sr_mean']:.0f}%" for b, rw in zip(bands, rows)]
    for c, (key, ylab) in enumerate([('gain', '并集增益（百分点）'), ('ngain', '归一化增益（增益 / 剩余空间）'), (None, '奖励对 − 种子对（百分点）')]):
        ax = axes[r, c]
        if key:
            for f, (name, col) in SER.items():
                y = [rw['fam'][f][key] for rw in rows]
                ax.plot(x, y, color=col, lw=2, marker='o', ms=8, mec='white', mew=2, zorder=3)
                ax.annotate(name, (x[-1], y[-1]), xytext=(8, {'S': 8, 'R': -10, 'A': 0}[f]), textcoords='offset points', color=TXT, va='center', fontsize=9)
            if key == 'gain' and all('noise' in rw for rw in rows):
                ax.plot(x, [rw['noise']['self_gain'] for rw in rows], color='#9c9c9c', lw=2, ls='--', zorder=2)
                ax.annotate('噪声下限\n（同一专家换机器）', (x[-1], rows[-1]['noise']['self_gain']), xytext=(8, 0), textcoords='offset points', color=TXT2, va='center', fontsize=8)
        else:
            y = [rw['diff']['R-S']['point'] for rw in rows]; lo = [rw['diff']['R-S']['lo'] for rw in rows]; hi = [rw['diff']['R-S']['hi'] for rw in rows]
            ax.axhline(0, color=TXT2, lw=1)
            ax.errorbar(x, y, yerr=[[a - b for a, b in zip(y, lo)], [b - a for a, b in zip(y, hi)]], color='#f47230', lw=2, marker='o', ms=8, mec='white', mew=2, capsize=4, zorder=3)
        ax.set_xticks(x, xt); ax.set_xlim(-0.3, len(x) - 0.3 + (0.9 if key else 0))
        ax.set_ylabel(ylab, color=TXT2); ax.grid(axis='y', color=GRID, lw=1); ax.set_axisbelow(True)
        for s in ['top', 'right']: ax.spines[s].set_visible(False)
        for s in ['left', 'bottom']: ax.spines[s].set_color('#bdbdbd')
        ax.tick_params(colors=TXT2)
        ax.set_title(f"{'3D' if dom == '3d' else 'Aero'}：{ylab.split('（')[0]}", color=TXT, fontsize=11, loc='left')
fig.text(0.0, -0.02, '同一台机器评测；R05 已剔除；误差棒为案例 + 奖励两层 bootstrap 95% CI。外推档在 Hard 之外再推一档，超出训练与测试分布。', color=TXT2, fontsize=8.5)
fig.savefig(os.path.join(D, 'fig_difficulty.png'), dpi=180, bbox_inches='tight', facecolor='white')
print('saved')
