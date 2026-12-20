"""Single-expert Hard evaluation on hard_final_v1 cases (1000 per domain).

Mirrors the frozen baseline path of hard_eval.py: Hard band sampler, fixed task
reward R00 weights, per-case scenario/reset seeds, deterministic expert actions,
PN composition for pn_residual, at most 2000 physical steps.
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
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from envs import E
from pn_control import command
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import gymnasium as gym
from gymnasium import spaces

HP = json.loads((HERE / 'hard_protocol.json').read_text())
FIXED = json.loads((HERE / 'cps_protocol.json').read_text())['fixed_cps_reward']
CASES_SHA = '578344309420163af61457969eb9b09fbf6da1170a5a9e04d4029294d0b288d6'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Shape(gym.Env):
    def __init__(self, dim):
        self.observation_space = spaces.Box(-np.inf, np.inf, (dim,), np.float32)
        self.action_space = spaces.Box(-1., 1., (2,), np.float32)


_A = None; _POL = None; _NORM = None


def load_policy(a):
    dim = 28 if a.domain == '3d' else 38
    d = Path(a.model_dir)
    norm = VecNormalize.load(str(d / 'vecnormalize.pkl'), DummyVecEnv([lambda: Shape(dim)]))
    norm.training = False; norm.norm_reward = False
    if a.algo == 'PORTABLE':
        m = torch.nn.Sequential(torch.nn.Linear(dim, 256), torch.nn.Tanh(), torch.nn.Linear(256, 256), torch.nn.Tanh(), torch.nn.Linear(256, 2))
        m.load_state_dict(torch.load(d / 'actor_only.pt', map_location='cpu', weights_only=True), strict=True); m.eval()
        def pol(x):
            with torch.no_grad(): return m(torch.as_tensor(x, dtype=torch.float32)).numpy()[0]
    else:
        import stable_baselines3 as sb
        cls = getattr(sb, a.algo)
        kw = dict(custom_objects={'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0, 'clip_range': lambda _: 0.2, 'clip_range_vf': None}) if a.algo == 'PPO' else {}
        model = cls.load(str(d / 'model.zip'), device='cpu', **kw)
        model.policy.set_training_mode(False)
        def pol(x): return model.predict(x, deterministic=True)[0][0]
    return pol, norm


def init_worker(a):
    global _A, _POL, _NORM
    _A = a; _POL, _NORM = load_policy(a)


def one_case(case):
    a = _A
    env = E.make_env(a.domain, 'pure', 'hard', seed=0); core = env.unwrapped.core
    for k, v in FIXED[a.domain].items(): setattr(core.p, k, v)
    env.rng = np.random.default_rng(case['scenario_seed'])
    obs, _ = env.reset(seed=case['reset_seed'])
    exp = E.sample_scenario(a.domain, 'hard', np.random.default_rng(case['scenario_seed']))
    assert abs(float(env.unwrapped.difficulty) - exp['difficulty']) < 1e-10
    p = core.p
    structural = np.array([p.a_max_ey, p.a_max_ez] if a.domain == '3d' else [p.a_struct_ey, p.a_struct_ez], dtype=float)
    steps = 0; ret = 0.
    while True:
        x = _NORM.normalize_obs(np.asarray(obs, dtype=np.float32)[None, :])
        act = np.clip(np.asarray(_POL(x), dtype=float), -1., 1.)
        if a.structure == 'pn_residual':
            act = np.clip(command(core, act, a.domain)['command_before_limits'] / structural, -1., 1.)
        obs, r, term, trunc, info = env.step(act.astype(np.float32)); steps += 1; ret += float(r)
        if term or trunc: break
        assert steps <= 2000
    env.close()
    flags = [k[5:] for k, v in info.items() if k.startswith('done_') and bool(v)]
    return dict(case_id=case['id'], success=int(bool(info.get('done_goal', False))), flag=(flags or ['?'])[0], steps=steps, ret=ret)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', required=True, choices=['PPO', 'SAC', 'TD3', 'PORTABLE'])
    ap.add_argument('--domain', required=True, choices=['3d', 'aero'])
    ap.add_argument('--structure', required=True, choices=['direct', 'pn_residual'])
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    assert sha(HERE / 'hard_cases.json') == CASES_SHA
    assert {d: dict(E.BANDS[d]['hard']) for d in E.BANDS} == {d: {k: tuple(v) for k, v in b.items()} for d, b in HP['distribution'].items()}
    cases = [c for c in json.loads((HERE / 'hard_cases.json').read_text()) if c['domain'] == a.domain]
    assert len(cases) == 1000
    if a.limit: cases = cases[:a.limit]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with mp.get_context('fork').Pool(a.workers, initializer=init_worker, initargs=(a,)) as pool:
        rows = pool.map(one_case, cases, chunksize=4)
    s = sum(r['success'] for r in rows)
    res = dict(algo=a.algo, domain=a.domain, structure=a.structure, model_dir=a.model_dir,
               model_sha256=sha(Path(a.model_dir) / ('actor_only.pt' if a.algo == 'PORTABLE' else 'model.zip')),
               normalizer_sha256=sha(Path(a.model_dir) / 'vecnormalize.pkl'),
               cases=len(rows), successes=s, success_rate=s / len(rows), cases_sha256=CASES_SHA,
               evaluator_sha256=sha(__file__), wall_s=time.time() - t, records=rows)
    tmp = out.with_suffix('.tmp'); tmp.write_text(json.dumps(res)); tmp.replace(out)
    print(json.dumps({k: v for k, v in res.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    main()
