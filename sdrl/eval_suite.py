"""Evaluation suites for one controller.

  --config  configs/<name>.json (experts, inputs, method, learner)
  --chooser 'selected' (runs/<name>/selected_checkpoint.json) | 'fixed:0' | 'fixed:1' | 'pn' | 'blend:0.5'
  --suite   hard      : our Hard 1000 (hard_final_v1)
            hold      : Hard 1000, first decision kept for the whole episode (gates only)
            c16       : original C00-C15 banks, 16 x 1000 (C00 all Easy ... C15 all Hard)
            noise     : first 500 Hard cases at N0, N1, N2, N3 (noise_spec.json)
            opponents : Hard 1000 under 14 pursuer guidance configurations
Writes one json with per-cell success and per-case success vectors (case order within cell).
"""
import argparse, hashlib, json, time
from pathlib import Path
import gate_env as G
import opponents as OPP

OPPONENTS = ['O0', 'PN1', 'PN2', 'PN4_PP', 'PP_PN4', 'PN5_PP', 'PP_PN5', 'O1', 'O2', 'O3', 'O4', 'O5', 'O6a', 'O6b']
NOISE = ['N0', 'N1', 'N2', 'N3']


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cell_summary(res):
    rows = res['rows']
    return dict(cases=len(rows), success=sum(r['success'] for r in rows), success_rate=res['success_rate'],
                mean_switches=res['mean_switches'], expert_step_share=res['expert_step_share'],
                flags={f: sum(r['flag'] == f for r in rows) for f in sorted({r['flag'] for r in rows})},
                vector=''.join(str(r['success']) for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True); ap.add_argument('--chooser', required=True)
    ap.add_argument('--suite', required=True, choices=['hard', 'hold', 'c16', 'noise', 'opponents'])
    ap.add_argument('--workers', type=int, default=16); ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text()); dom = cfg['domain']
    chooser = a.chooser
    if chooser == 'selected':
        chooser = json.loads((Path(cfg['output']) / 'selected_checkpoint.json').read_text())['checkpoint']
    t = time.time(); cells = {}
    hard = G.hard_cases(dom)
    lim = (lambda xs: xs[:a.limit]) if a.limit else (lambda xs: xs)
    if a.suite in ('hard', 'hold'):
        cells['hard'] = cell_summary(G.evaluate(cfg, chooser, lim(hard), a.workers, hold=a.suite == 'hold'))
    elif a.suite == 'c16':
        cases = G.c16_cases(dom)
        if a.limit: cases = [c for c in cases if c['case_id'] < a.limit]
        res = G.evaluate(cfg, chooser, cases, a.workers)
        for cell in sorted({r['cell'] for r in res['rows']}):
            rows = [r for r in res['rows'] if r['cell'] == cell]
            sub = dict(rows=rows, success_rate=sum(r['success'] for r in rows) / len(rows),
                       mean_switches=sum(r['switches'] for r in rows) / len(rows),
                       expert_step_share=[sum(r['expert_steps'][k] for r in rows) / max(1, sum(r['steps'] for r in rows)) for k in range(2)])
            cells[cell] = cell_summary(sub)
    elif a.suite == 'noise':
        for lv in NOISE:
            cells[lv] = cell_summary(G.evaluate(cfg, chooser, lim(hard[:500]), a.workers, opts=dict(noise=lv)))
    else:
        for o in OPPONENTS:
            assert o == 'O0' or o in OPP.GROUPS
            cells[o] = cell_summary(G.evaluate(cfg, chooser, lim(hard), a.workers, opts=dict(opponent=o)))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    rep = dict(config=cfg['name'], domain=dom, chooser=a.chooser, chooser_path=chooser, suite=a.suite, limit=a.limit,
               cells=cells, wall_s=round(time.time() - t, 1),
               code_sha256={n: sha(Path(G.__file__).parent / n) for n in ('gate_env.py', 'eval_suite.py', 'opponents.py', 'noise.py')})
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(rep)); tmp.replace(out)
    print(json.dumps({k: (v['success'], v['cases']) for k, v in cells.items()}), flush=True)


if __name__ == '__main__':
    main()
