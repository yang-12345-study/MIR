"""Run eval_band.py for every (expert, band) with bounded concurrency; skips finished outputs."""
import json, os, re, subprocess, sys, time
from pathlib import Path
R = Path(sys.argv[1]); PY = sys.argv[2]; CONC = int(sys.argv[3]); WORKERS = int(sys.argv[4]); BANDS = sys.argv[5].split(',')
pat = re.compile(r'^(3d|aero)_(R\d\d)_(direct|pn_residual)_s(\d)$')
jobs = []
for band in BANDS:
    for m in sorted((R / 'difficulty/models/runs/PPO').iterdir()):
        g = pat.match(m.name)
        if not g: continue
        cases = R / ('code/hard_cases.json' if band == 'hard' else 'difficulty/band_cases.json')
        jobs.append((band, m.name, g[1], g[3], cases))
env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1')
running = []
def launch(j):
    band, eid, dom, st, cases = j
    out = R / f'difficulty/out/{band}/{eid}.json'
    if out.exists(): return None
    log = open(R / f'difficulty/logs/{band}_{eid}.log', 'w')
    cmd = [PY, str(R / 'difficulty/eval_band.py'), '--code', str(R / 'code'), '--domain', dom, '--structure', st, '--band', band,
           '--cases', str(cases), '--model-dir', str(R / f'difficulty/models/runs/PPO/{eid}/selected'), '--out', str(out), '--workers', str(WORKERS)]
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
(R / 'difficulty/logs').mkdir(parents=True, exist_ok=True)
q = list(jobs)
while q or running:
    if (R / 'difficulty/STOP').exists(): q = []
    running = [p for p in running if p.poll() is None]
    while q and len(running) < CONC:
        p = launch(q.pop(0))
        if p: running.append(p)
    time.sleep(2)
print('ALL_DONE', time.strftime('%F %T'), flush=True)
