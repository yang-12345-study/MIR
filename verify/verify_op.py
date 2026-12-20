"""Verify the outcome reward (O00) and full process reward (P04) against the native R00.

Mode 'dump' (run once with the ORIGINAL code dir and once with the PATCHED code dir):
  rolls out a fixed R00 expert for N Easy episodes per (domain, structure) with reward id R00
  and writes per-step rewards + observation hashes, so the two dumps can be compared bit-for-bit.
Mode 'check' (PATCHED code dir only): lockstep R00 / P04 / O00 envs driven by the same actions;
  checks physics identity, P04 == R00, O00 = terminal-only outcome, native_reward bookkeeping,
  and reports how much of the R00 return comes from per-step process terms.
Usage:
  python verify_op.py dump  <code_dir> <experts_dir> <out.json> [N]
  python verify_op.py check <code_dir> <experts_dir> <out.json> [N]
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

mode, CODE, EXP, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
N = int(sys.argv[5]) if len(sys.argv) > 5 else 30
sys.path.insert(0, str(CODE))
import torch
torch.set_num_threads(1)
import envs
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import gymnasium as gym
from gymnasium import spaces

POLICIES = {('3d', 'direct'): '3d_R00_direct_s1', ('3d', 'pn_residual'): '3d_R00_pn_residual_s1',
            ('aero', 'direct'): 'aero_R00_direct_s2', ('aero', 'pn_residual'): 'aero_R00_pn_residual_s1'}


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


def h(o): return hashlib.sha1(np.asarray(o, np.float32).tobytes()).hexdigest()[:12]


out = {}
for (dom, st), eid in POLICIES.items():
    pol = policy(dom, eid); rows = []
    for ep in range(N):
        seed = 7300 + ep
        if mode == 'dump':
            env = envs.ExpertEnv(dom, 'R00', st, seed, trace=True); obs, _ = env.reset(seed=seed)
            rs, hs = [], [h(obs)]
            while True:
                obs, r, term, trunc, info = env.step(pol(obs)); rs.append(float(r)); hs.append(h(obs))
                if term or trunc: break
            rows.append(dict(seed=seed, rewards=rs, hashes=hs, flags=[k for k, v in info.items() if k.startswith('done_') and v]))
            continue
        E = {rid: envs.ExpertEnv(dom, rid, st, seed, trace=True) for rid in ('R00', 'P04', 'O00')}
        obs = {rid: e.reset(seed=seed)[0] for rid, e in E.items()}
        assert h(obs['R00']) == h(obs['P04']) == h(obs['O00'])
        ret = {rid: 0. for rid in E}; nonterm_nonzero = 0; steps = 0
        while True:
            a = pol(obs['R00']); res = {rid: e.step(a) for rid, e in E.items()}; steps += 1
            oR, rR, tR, uR, iR = res['R00']; oP, rP, tP, uP, iP = res['P04']; oO, rO, tO, uO, iO = res['O00']
            assert h(oR) == h(oP) == h(oO) and tR == tP == tO and uR == uP == uO, 'physics differs'
            assert rR == rP, 'P04 != R00'
            assert iO['native_reward'] == rR, 'native_reward bookkeeping'
            if not (tO or uO) and rO != 0.: nonterm_nonzero += 1
            for rid, r in (('R00', rR), ('P04', rP), ('O00', rO)): ret[rid] += r
            obs = {'R00': oR, 'P04': oP, 'O00': oO}
            if tR or uR: break
        flags = [k for k, v in iO.items() if k.startswith('done_') and v]
        terms = iR['reward_terms_episode']
        terminal_keys = {'R_GOAL', 'R_CAUGHT', 'R_OOB', 'R_CRASH', 'R_TIMEOUT', 'goal_time_w', 'timeout_dist_w'}
        terminal = sum(v for k, v in terms.items() if k in terminal_keys)
        process = sum(v for k, v in terms.items() if k not in terminal_keys)
        rows.append(dict(seed=seed, steps=steps, flags=flags, ret_R00=ret['R00'], ret_O00=ret['O00'],
                         outcome_logged=iO['reward_terms_episode']['outcome'], nonterm_nonzero=nonterm_nonzero,
                         terminal_part=terminal, process_part=process, terms=terms,
                         native_logged_equal=abs(sum(iO['native_terms_episode'].values()) - ret['R00']) < 1e-6))
    out[f'{dom}|{st}'] = rows
    if mode == 'check':
        allowed = {1000.0, -220.0, -500.0}
        bad = [r['seed'] for r in rows if r['ret_O00'] not in allowed or r['nonterm_nonzero'] or abs(r['outcome_logged'] - r['ret_O00']) > 1e-9 or not r['native_logged_equal']]
        sr = np.mean([('done_goal' in r['flags']) for r in rows])
        pp = np.array([r['process_part'] for r in rows]); tp = np.array([r['terminal_part'] for r in rows])
        print(f"{dom:4s} {st:11s} eps={len(rows)} SR={sr:.2f} O00 returns={sorted(set(r['ret_O00'] for r in rows))} bad={bad} "
              f"| R00 return: terminal mean {tp.mean():+.1f}, process mean {pp.mean():+.1f}, |process|/(|process|+|terminal|) {np.mean(np.abs(pp) / (np.abs(pp) + np.abs(tp))):.2f}")
    else:
        print(dom, st, 'dumped', len(rows))
OUT.write_text(json.dumps(out))
