import sys, json, numpy as np
from pathlib import Path
CODE, EXP = Path(sys.argv[1]), Path(sys.argv[2]); sys.path.insert(0, str(CODE))
import torch; torch.set_num_threads(1)
import envs
sys.argv = sys.argv[:1]
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import gymnasium as gym
from gymnasium import spaces
G = {'A 推进': ['progress_w', 'step_cost'], 'B 导引/航路': ['align_w', 'los_rate_goal_w', 'centerline_y_w', 'centerline_z_w'],
     'C 规避': ['safety_w', 'danger_dist_penalty_w_p1', 'danger_dist_penalty_w_p2', 'danger_w_p1', 'danger_w_p2'],
     'D 控制代价': ['ctrl_cost', 'jerk_cost_w', 'full_input_quadratic', 'aero_sat_cost', 'energy_cost']}
class Shape(gym.Env):
    def __init__(self, dim):
        self.observation_space = spaces.Box(-np.inf, np.inf, (dim,), np.float32); self.action_space = spaces.Box(-1., 1., (2,), np.float32)
for dom, st, eid in [('3d', 'direct', '3d_R00_direct_s1'), ('aero', 'direct', 'aero_R00_direct_s2')]:
    d = EXP / eid / 'selected'
    norm = VecNormalize.load(str(d / 'vecnormalize.pkl'), DummyVecEnv([lambda: Shape(28 if dom == '3d' else 38)])); norm.training = False
    m = PPO.load(str(d / 'model.zip'), device='cpu', custom_objects={'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0, 'clip_range': lambda _: 0.2, 'clip_range_vf': None})
    vals = {g: [] for g in G}; sums = {g: [] for g in G}
    for ep in range(10):
        e = envs.ExpertEnv(dom, 'R00', st, 500 + ep, trace=True); o, _ = e.reset(seed=500 + ep); s = {g: 0. for g in G}
        while True:
            o, r, t, u, _ = e.step(m.predict(norm.normalize_obs(o[None, :]), deterministic=True)[0][0])
            terms = {}
            for vv in (e.core._audit_reward_terms, e.base._audit_reward_terms):
                for k, v in vv.items(): terms[k] = terms.get(k, 0.) + v
            if not (t or u):
                for g, ks in G.items():
                    x = sum(terms.get(k, 0.) for k in ks); vals[g].append(x); s[g] += x
            if t or u: break
        for g in G: sums[g].append(s[g])
    print(dom, st, ' | '.join(f"{g}: 每步均值 {np.mean(vals[g]):+.3f} 每步RMS {np.sqrt(np.mean(np.square(vals[g]))):.3f} 回合合计 {np.mean(sums[g]):+.0f}" for g in G))
