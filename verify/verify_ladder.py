"""Verify the reward ladder O00 -> O01 -> P01 -> P02 -> P03 -> P04(=R00) in lockstep.

All envs are driven by the same actions (fixed R00 expert) from the same seed. Per step it checks:
identical observations/terminations across all rewards; P04 == R00; a terms-mode env holding every
label reproduces R00 exactly; every ladder level equals the sum of its labels taken from an
independent R00 trace; O00 equals the terminal labels. It reports the mean episode return of
each level and the increment each level adds, plus the per-step time overhead of terms mode.
Usage: python verify_ladder.py <code_dir> <experts_dir> <out.json> [N]
"""
import json, sys, time
from pathlib import Path
import numpy as np

CODE, EXP, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 20
sys.path.insert(0, str(CODE))
import torch
torch.set_num_threads(1)
import envs
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import gymnasium as gym
from gymnasium import spaces

LEVELS = ['O00', 'O01', 'P01', 'P02', 'P03', 'P04']
TERMINAL = {'R_GOAL', 'R_CAUGHT', 'R_OOB', 'R_CRASH', 'R_TIMEOUT'}
POLICIES = {('3d', 'direct'): '3d_R00_direct_s1', ('3d', 'pn_residual'): '3d_R00_pn_residual_s1',
            ('aero', 'direct'): 'aero_R00_direct_s2', ('aero', 'pn_residual'): 'aero_R00_pn_residual_s1'}
for dom in ('3d', 'aero'):   # in-memory only: a terms-mode entry with every label
    r00 = next(r for r in envs.CATALOG['domains'][dom]['rewards'] if r['id'] == 'R00')
    envs.CATALOG['domains'][dom]['rewards'].append(dict(id='XALL', reward_weights=dict(r00['reward_weights']),
                                                        reward_mode='terms', terms=sorted(envs.KNOWN_TERMS)))
TERMSETS = {dom: {r['id']: set(r.get('terms', [])) for r in envs.CATALOG['domains'][dom]['rewards']} for dom in ('3d', 'aero')}


class Shape(gym.Env):
    def __init__(self, dim):
        self.observation_space = spaces.Box(-np.inf, np.inf, (dim,), np.float32)
        self.action_space = spaces.Box(-1., 1., (2,), np.float32)


def policy(dom, eid):
    d = EXP / eid / 'selected'
    norm = VecNormalize.load(str(d / 'vecnormalize.pkl'), DummyVecEnv([lambda: Shape(28 if dom == '3d' else 38)]))
    norm.training = False; norm.norm_reward = False
    m = PPO.load(str(d / 'model.zip'), device='cpu', custom_objects={'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0,
                                                                     'clip_range': lambda _: 0.2, 'clip_range_vf': None})
    return lambda o: m.predict(norm.normalize_obs(np.asarray(o, np.float32)[None, :]), deterministic=True)[0][0]


out = {}; report = []
for (dom, st), eid in POLICIES.items():
    pol = policy(dom, eid); rets = {k: [] for k in LEVELS}; fails = 0; nsteps = 0
    for ep in range(N):
        seed = 9100 + ep
        ids = ['R00'] + LEVELS + ['XALL']
        E = {rid: envs.ExpertEnv(dom, rid, st, seed, trace=(rid == 'R00')) for rid in ids}
        obs = {rid: e.reset(seed=seed)[0] for rid, e in E.items()}
        ret = {rid: 0. for rid in ids}
        while True:
            a = pol(obs['R00'])
            E['R00'].core._audit_reward_terms = {}; E['R00'].base._audit_reward_terms = {}
            res = {rid: e.step(a) for rid, e in E.items()}; nsteps += 1
            ref_terms = {}
            for vals in (E['R00'].core._audit_reward_terms, E['R00'].base._audit_reward_terms):
                for k, v in vals.items(): ref_terms[k] = ref_terms.get(k, 0.) + v
            oR, rR, tR, uR, _ = res['R00']
            for rid in ids:
                o, r, t, u, _ = res[rid]
                ok = np.array_equal(o, oR) and t == tR and u == uR
                if rid in ('P04', 'XALL'): ok &= abs(r - rR) <= 1e-9 * max(1., abs(rR))
                elif rid == 'O00': ok &= abs(r - sum(v for k, v in ref_terms.items() if k in TERMINAL)) <= 1e-9
                elif rid != 'R00': ok &= abs(r - sum(v for k, v in ref_terms.items() if k in TERMSETS[dom][rid])) <= 1e-9
                fails += (not ok); ret[rid] += r
            obs = {rid: res[rid][0] for rid in ids}
            if tR or uR: break
        for k in LEVELS: rets[k].append(ret[k])
    # timing: native R00 vs terms-mode P02, no logging
    tm = {}
    for rid in ('R00', 'P02'):
        e = envs.ExpertEnv(dom, rid, st, 1, trace=False); o, _ = e.reset(seed=1); t0 = time.perf_counter(); n = 0
        while n < 3000:
            o, r, t, u, _ = e.step(pol(o)); n += 1
            if t or u: o, _ = e.reset(seed=n)
        tm[rid] = (time.perf_counter() - t0) / n * 1e6
    means = {k: float(np.mean(v)) for k, v in rets.items()}
    inc = {LEVELS[i]: means[LEVELS[i]] - means[LEVELS[i - 1]] for i in range(1, len(LEVELS))}
    out[f'{dom}|{st}'] = dict(episodes=N, steps=nsteps, check_failures=fails, mean_return=means, increment=inc, us_per_step=tm)
    report.append(f"{dom:4s} {st:11s} eps={N} steps={nsteps} failures={fails} | " +
                  ' '.join(f"{k}={means[k]:+.0f}" for k in LEVELS) + ' | step time native %.0fus terms %.0fus' % (tm['R00'], tm['P02']))
OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
print('\n'.join(report))
