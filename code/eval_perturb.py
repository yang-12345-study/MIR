"""Perturbation-stability evaluation on hard_final_v1 cases.

Same path as eval_hard.py (Hard band, fixed R00 task weights, deterministic
expert, PN composition for pn_residual, <=2000 steps). After the scenario is
injected, the evader's initial lateral/vertical position and heading are
shifted by a small paired perturbation, and the derived initial quantities
(pursuer headings, previous distances, observation) are recomputed the same way
the scenario injector computes them.

Perturbation j of case c uses rng([case_id, j, 7771]) so every expert sees the
identical perturbed initial state. j=0 is the unperturbed case and must
reproduce eval_hard.py exactly.
"""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
from pathlib import Path
import argparse, json, math, multiprocessing as mp, sys, time
import numpy as np
import torch
torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_hard as EH
from eval_hard import E, FIXED, CASES_SHA, sha, load_policy
from pn_control import command

# (sigma_pos_m, sigma_heading_deg) per perturbation index; 0 = unperturbed
SCALES = {'micro': (10.0, 0.25), 'small': (50.0, 1.0)}
PLAN = [('none', 0)] + [('micro', i) for i in range(1, 5)] + [('small', i) for i in range(5, 9)]

_A = None; _POL = None; _NORM = None


def init_worker(a):
    global _A, _POL, _NORM
    _A = a; _POL, _NORM = load_policy(a)


def perturb(env, domain, case_id, j, scale):
    if scale == 'none':
        return None
    sp, sh = SCALES[scale]
    rng = np.random.default_rng([int(case_id), int(j), 7771])
    dy, dz = rng.normal(0.0, sp, 2); dpsi = math.radians(float(rng.normal(0.0, sh)))
    core = env.unwrapped.core; p = core.p
    goal = np.array(p.goal_pos, np.float32)
    _, psg_old = E._los(domain, goal - core.e_pos)
    core.e_pos = np.array([float(core.e_pos[0]), float(core.e_pos[1]) + dy, float(core.e_pos[2]) + dz], np.float32)
    _, psg_new = E._los(domain, goal - core.e_pos)
    core.psi_e = E._wrap(core.psi_e + (psg_new - psg_old) + dpsi)
    for k in range(2):
        thp, psp = E._los(domain, core.e_pos - core.p_pos[k])
        core.theta_p[k] = float(np.clip(thp, -p.theta_p_limit, p.theta_p_limit))
        core.psi_p[k] = E._wrap(psp)
    d_goal = float(np.linalg.norm(core.e_pos - goal))
    d1 = float(np.linalg.norm(core.e_pos - core.p_pos[0]))
    d2 = float(np.linalg.norm(core.e_pos - core.p_pos[1]))
    H0 = env.H0
    for f, v in [('prev_d_goal', d_goal), ('prev_d1', d1), ('prev_d2', d2), ('prev_dmin', min(d1, d2)),
                 ('prev_abs_y', abs(float(core.e_pos[1]))), ('prev_abs_z', abs(float(core.e_pos[2]) - H0))]:
        if hasattr(core, f):
            setattr(core, f, v)
    core._update_obs(d_goal, d1, d2, float(env.unwrapped.difficulty))
    return core.obs.copy()


def one(task):
    case, j, scale = task
    a = _A
    env = E.make_env(a.domain, 'pure', 'hard', seed=0); core = env.unwrapped.core
    for k, v in FIXED[a.domain].items(): setattr(core.p, k, v)
    env.rng = np.random.default_rng(case['scenario_seed'])
    obs, _ = env.reset(seed=case['reset_seed'])
    o2 = perturb(env, a.domain, case['case_id'], j, scale)
    if o2 is not None: obs = o2
    p = core.p
    structural = np.array([p.a_max_ey, p.a_max_ez] if a.domain == '3d' else [p.a_struct_ey, p.a_struct_ez], dtype=float)
    steps = 0
    while True:
        x = _NORM.normalize_obs(np.asarray(obs, dtype=np.float32)[None, :])
        act = np.clip(np.asarray(_POL(x), dtype=float), -1., 1.)
        if a.structure == 'pn_residual':
            act = np.clip(command(core, act, a.domain)['command_before_limits'] / structural, -1., 1.)
        obs, r, term, trunc, info = env.step(act.astype(np.float32)); steps += 1
        if term or trunc: break
        assert steps <= 2000
    env.close()
    flags = [k[5:] for k, v in info.items() if k.startswith('done_') and bool(v)]
    return j, case['case_id'], int(bool(info.get('done_goal', False))), (flags or ['?'])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', default='PPO', choices=['PPO', 'SAC', 'TD3'])
    ap.add_argument('--domain', required=True, choices=['3d', 'aero'])
    ap.add_argument('--structure', required=True, choices=['direct', 'pn_residual'])
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    assert sha(HERE / 'hard_cases.json') == CASES_SHA
    cases = [c for c in json.loads((HERE / 'hard_cases.json').read_text()) if c['domain'] == a.domain]
    assert len(cases) == 1000
    if a.limit: cases = cases[:a.limit]
    tasks = [(c, j, s) for j, (s, _) in enumerate(PLAN) for c in cases]
    t0 = time.time()
    with mp.get_context('fork').Pool(a.workers, initializer=init_worker, initargs=(a,)) as pool:
        rows = pool.map(one, tasks, chunksize=8)
    n = len(cases); vec = {j: ['0'] * n for j in range(len(PLAN))}; flag = {j: [''] * n for j in range(len(PLAN))}
    pos = {c['case_id']: i for i, c in enumerate(cases)}
    for j, cid, s, f in rows:
        vec[j][pos[cid]] = str(s); flag[j][pos[cid]] = f[0]
    out = dict(algo=a.algo, domain=a.domain, structure=a.structure, model_dir=a.model_dir, cases=n,
               cases_sha256=CASES_SHA, scales=SCALES, plan=PLAN,
               vectors={str(j): ''.join(vec[j]) for j in vec}, flags={str(j): ''.join(flag[j]) for j in flag},
               sr={str(j): sum(map(int, vec[j])) / n for j in vec}, seconds=round(time.time() - t0, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    print(json.dumps(dict(out=a.out, sr=out['sr'], seconds=out['seconds'])))


if __name__ == '__main__':
    main()
