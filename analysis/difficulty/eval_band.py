"""Single-expert evaluation on an arbitrary difficulty band.

Same rollout path as code/eval_hard.py (fixed task reward R00, per-case
scenario/reset seeds, deterministic actions, PN composition for pn_residual,
<=2000 steps); only the case list and the scenario band change.
Band 'xhard' is an extrapolation band one step beyond Hard (see XHARD).
"""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'
from pathlib import Path
import argparse, hashlib, json, multiprocessing as mp, sys, time
import numpy as np
import torch
torch.set_num_threads(1)
ap = argparse.ArgumentParser()
ap.add_argument('--code', required=True)
ap.add_argument('--algo', default='PPO', choices=['PPO'])
ap.add_argument('--domain', required=True, choices=['3d', 'aero'])
ap.add_argument('--structure', required=True, choices=['direct', 'pn_residual'])
ap.add_argument('--band', required=True, choices=['easy', 'medium', 'hard', 'xhard'])
ap.add_argument('--cases', required=True)
ap.add_argument('--model-dir', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--workers', type=int, default=16)
ap.add_argument('--limit', type=int, default=0)
A = ap.parse_args()
CODE = Path(A.code).resolve(); sys.path.insert(0, str(CODE))
from envs import E
from pn_control import command
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import gymnasium as gym
from gymnasium import spaces

FIXED = json.loads((CODE / 'cps_protocol.json').read_text())['fixed_cps_reward']
HP = json.loads((CODE / 'hard_protocol.json').read_text())
assert {d: dict(E.BANDS[d]['hard']) for d in E.BANDS} == {d: {k: tuple(v) for k, v in b.items()} for d, b in HP['distribution'].items()}
XHARD = {'3d': dict(diff=(1.08, 1.16), yaw=(60, 90), px=(4000, 4800), gx=(9000, 10000)),
         'aero': dict(diff=(1.32, 1.42), yaw=(60, 90), px=(4000, 4800), gx=(9000, 10000))}
for d in XHARD: E.BANDS[d]['xhard'] = XHARD[d]


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Shape(gym.Env):
    def __init__(self, dim):
        self.observation_space = spaces.Box(-np.inf, np.inf, (dim,), np.float32)
        self.action_space = spaces.Box(-1., 1., (2,), np.float32)


_POL = None; _NORM = None


def init_worker():
    global _POL, _NORM
    import stable_baselines3 as sb
    dim = 28 if A.domain == '3d' else 38
    d = Path(A.model_dir)
    _NORM = VecNormalize.load(str(d / 'vecnormalize.pkl'), DummyVecEnv([lambda: Shape(dim)]))
    _NORM.training = False; _NORM.norm_reward = False
    kw = dict(custom_objects={'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0, 'clip_range': lambda _: 0.2, 'clip_range_vf': None})
    model = sb.PPO.load(str(d / 'model.zip'), device='cpu', **kw); model.policy.set_training_mode(False)
    _POL = lambda x: model.predict(x, deterministic=True)[0][0]


def one_case(case):
    env = E.make_env(A.domain, 'pure', A.band, seed=0); core = env.unwrapped.core
    for k, v in FIXED[A.domain].items(): setattr(core.p, k, v)
    env.rng = np.random.default_rng(case['scenario_seed'])
    obs, _ = env.reset(seed=case['reset_seed'])
    exp = E.sample_scenario(A.domain, A.band, np.random.default_rng(case['scenario_seed']))
    assert abs(float(env.unwrapped.difficulty) - exp['difficulty']) < 1e-10
    p = core.p
    structural = np.array([p.a_max_ey, p.a_max_ez] if A.domain == '3d' else [p.a_struct_ey, p.a_struct_ez], dtype=float)
    steps = 0
    while True:
        x = _NORM.normalize_obs(np.asarray(obs, dtype=np.float32)[None, :])
        act = np.clip(np.asarray(_POL(x), dtype=float), -1., 1.)
        if A.structure == 'pn_residual':
            act = np.clip(command(core, act, A.domain)['command_before_limits'] / structural, -1., 1.)
        obs, r, term, trunc, info = env.step(act.astype(np.float32)); steps += 1
        if term or trunc: break
        assert steps <= 2000
    env.close()
    flags = [k[5:] for k, v in info.items() if k.startswith('done_') and bool(v)]
    return dict(case_id=case['id'], success=int(bool(info.get('done_goal', False))), flag=(flags or ['?'])[0], steps=steps, **exp)


def main():
    cases = [c for c in json.loads(Path(A.cases).read_text()) if c['domain'] == A.domain and c['band'] == A.band]
    assert len(cases) == 1000, len(cases)
    if A.limit: cases = cases[:A.limit]
    out = Path(A.out); out.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with mp.get_context('fork').Pool(A.workers, initializer=init_worker) as pool:
        rows = pool.map(one_case, cases, chunksize=4)
    s = sum(r['success'] for r in rows)
    res = dict(algo=A.algo, domain=A.domain, structure=A.structure, band=A.band, model_dir=A.model_dir,
               model_sha256=sha(Path(A.model_dir) / 'model.zip'), normalizer_sha256=sha(Path(A.model_dir) / 'vecnormalize.pkl'),
               cases=len(rows), successes=s, success_rate=s / len(rows), cases_sha256=sha(A.cases),
               band_def=E.BANDS[A.domain][A.band], evaluator_sha256=sha(__file__), wall_s=time.time() - t, records=rows)
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(res)); tmp.replace(out)
    print(json.dumps({k: v for k, v in res.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    main()
