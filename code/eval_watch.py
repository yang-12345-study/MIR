"""Per-host watcher: Hard-evaluate every finished expert under <root>/runs.

Loops until the training queue is finished and no evaluation is pending.
Launches at most --max concurrent evals and only when CPU load leaves room.
Results: <root>/eval/<ALGO>/<eid>_s<seed>.json ; logs in <root>/eval/logs.
"""
import argparse, fcntl, json, os, re, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True)
ap.add_argument('--max', type=int, default=2)
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--frac', type=float, default=0.92)
ap.add_argument('--queues', nargs='*', default=['queue'])
ap.add_argument('--algos', nargs='*', default=None, help='only evaluate runs under these runs/<ALGO> dirs')
a = ap.parse_args()
R = Path(a.root); EV = R / 'eval'; (EV / 'logs').mkdir(parents=True, exist_ok=True)
lock = open(EV / 'watch.lock', 'a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
host = json.loads((R / 'queue' / 'host.json').read_text())
py = host['python']; env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                                CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1', **host.get('env', {}))
pat = re.compile(r'^(3d|aero)_([ROP]\d\d)_(direct|pn_residual)_s(\d)$')
ALGO = {'PPOP': 'PPO', 'PPOL': 'PPO'}
running = {}; failed = {}; last = 0
while True:
    for k, (p, f) in list(running.items()):
        if p.poll() is not None:
            f.close(); del running[k]
            if p.returncode != 0: failed[k] = failed.get(k, 0) + 1
    todo = []
    for done in sorted(R.glob('runs/*/*/completed.json')):
        run = done.parent; algo = run.parent.name; m = pat.match(run.name)
        if a.algos and algo not in a.algos: continue
        if not m or not (run / 'selected' / 'model.zip').exists(): continue
        key = f'{algo}/{run.name}'; out = EV / algo / (run.name + '.json')
        if out.exists() or key in running or failed.get(key, 0) >= 2: continue
        todo.append((key, algo, m, run, out))
    load = os.getloadavg()[0]; ncpu = os.cpu_count()
    if todo and len(running) < a.max and time.time() - last > 30 and load + a.workers <= ncpu * a.frac:
        key, algo, m, run, out = todo[0]
        f = open(EV / 'logs' / (algo + '_' + run.name + '.log'), 'a')
        cmd = py + ['-u', 'eval_hard.py', '--algo', ALGO.get(algo, algo), '--domain', m.group(1), '--structure', m.group(3),
                    '--model-dir', str(run / 'selected'), '--out', str(out), '--workers', str(a.workers)]
        running[key] = (subprocess.Popen(cmd, cwd=str(R / 'code'), env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT), f)
        last = time.time()
    try:
        qs = [json.loads((R / d / 'status.json').read_text()) for d in a.queues]; qdone = all(not q['pending'] and not q['running'] for q in qs)
    except Exception:
        qdone = False
    (EV / 'watch_status.json').write_text(json.dumps(dict(updated=time.strftime('%Y-%m-%dT%H:%M:%S'),
        evaluated=len(list(EV.glob('*/*.json'))), running=list(running), todo=len(todo), failed=failed, load=load)))
    if qdone and not todo and not running: break
    time.sleep(20)
