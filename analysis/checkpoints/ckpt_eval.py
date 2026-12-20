"""Hard-evaluate intermediate checkpoints of finished phase-1 PPO runs.

Runs on a host. For every runs/PPO/<eid> with completed.json (phase-1 reward ids R00-R09),
evaluates checkpoints/step_<N> for the requested steps with code/eval_hard.py.
Results: <root>/ckpt_eval/<tag>/<eid>/step_<N>.json ; logs in <root>/ckpt_eval/<tag>/logs.
Steps are processed in priority order (all runs at one step before the next step), so a partial
run already gives complete step slices. Launches only when CPU load leaves room.
"""
import argparse, fcntl, json, os, re, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True)
ap.add_argument('--tag', default='main')
ap.add_argument('--steps', default='50,10,30,20,40,5,15,25,35,45', help='millions, in priority order')
ap.add_argument('--max', type=int, default=2)
ap.add_argument('--workers', type=int, default=16)
ap.add_argument('--frac', type=float, default=0.8)
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--only', default='')
a = ap.parse_args()
R = Path(a.root); OUT = R / 'ckpt_eval' / a.tag; (OUT / 'logs').mkdir(parents=True, exist_ok=True)
lock = open(OUT / 'run.lock', 'a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
host = json.loads((R / 'queue' / 'host.json').read_text())
py = host['python']; env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                                CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1', **host.get('env', {}))
pat = re.compile(r'^(3d|aero)_(R\d\d)_(direct|pn_residual)_s(\d)$')
steps = [int(float(s) * 1_000_000) for s in a.steps.split(',')]
runs = []
for done in sorted(R.glob('runs/PPO/*/completed.json')):
    run = done.parent; m = pat.match(run.name)
    if m and (not a.only or run.name in a.only.split(',')): runs.append((run, m))
todo = [(st, run, m) for st in steps for run, m in runs if (run / 'checkpoints' / f'step_{st}' / 'model.zip').exists()]
ncpu = os.cpu_count(); running = {}; failed = {}; t0 = time.time(); last = 0


def status(final=False):
    done = sum(1 for st, run, m in todo if (OUT / run.name / f'step_{st}.json').exists())
    (OUT / 'status.json').write_text(json.dumps(dict(total=len(todo), done=done, running=len(running),
        failed=failed, runs=len(runs), steps=steps, elapsed_s=round(time.time() - t0), final=final)))


while True:
    for k, (p, f) in list(running.items()):
        if p.poll() is not None:
            f.close(); del running[k]
            if p.returncode != 0: failed[k] = failed.get(k, 0) + 1
    pend = [(st, run, m) for st, run, m in todo
            if not (OUT / run.name / f'step_{st}.json').exists() and f'{run.name}@{st}' not in running
            and failed.get(f'{run.name}@{st}', 0) < 2]
    if not pend and not running: break
    load = os.getloadavg()[0]
    if pend and len(running) < a.max and time.time() - last > 5 and load + a.workers <= ncpu * a.frac:
        st, run, m = pend[0]; key = f'{run.name}@{st}'
        out = OUT / run.name / f'step_{st}.json'; out.parent.mkdir(parents=True, exist_ok=True)
        f = open(OUT / 'logs' / f'{run.name}_step_{st}.log', 'w')
        cmd = py + ['-u', 'eval_hard.py', '--algo', 'PPO', '--domain', m.group(1), '--structure', m.group(3),
                    '--model-dir', str(run / 'checkpoints' / f'step_{st}'), '--out', str(out), '--workers', str(a.workers)]
        if a.limit: cmd += ['--limit', str(a.limit)]
        running[key] = (subprocess.Popen(cmd, cwd=str(R / 'code'), env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT), f)
        last = time.time()
    status(); time.sleep(3)
status(final=True)
(OUT / 'DONE').write_text(time.strftime('%Y-%m-%dT%H:%M:%S'))
