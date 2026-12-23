"""SDRL suite: high-level controller over two frozen pn_residual experts (reward_comp env).

cfg['method']   : 'discrete' (SDRL gate; also DQN shared-Q via cfg['learner']='dqn'),
                  'soft_moe' (continuous blend weight of the two complete actions),
                  'duration' (joint expert x commitment, DURATIONS physical steps).
cfg['inputs']   : subset of GROUPS in SDRL meta-state order:
                  O || [a_0, a_1, a_1-a_0] || [V_0, V_1, V_1-V_0] || [e(z_{t-1}), d_t/D] || rho_t.
Experts         : PPO value = V(s); TD3/SAC value = Q1(s, mu(s)) on the expert's own action.
Noise           : noise_spec.json; experts and gate share one noisy measurement per physical step,
                  analytic PN reads the true core state (same as the original campaign).
Opponents       : opponents.py patches the pursuer guidance law (O0 = environment default PN3/PN3).
Cases           : our Hard / Medium-dev banks (scenario_seed + reset_seed) and the original C16 banks
                  (C00/C15 'common', C01-C14 'mixed' with resolved scenario + restored inject RNG state).
Per-case execution mirrors code/eval_hard.py (fresh env, fixed task reward, deterministic experts,
PN composition, at most 2000 physical steps).
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(k, '1')
import json, sys
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
CODE = Path(os.environ['RC_CODE'])
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(HERE))
from envs import E
from pn_control import command
import noise as NZ
import opponents as OPP
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

FIXED = json.loads((CODE / 'cps_protocol.json').read_text())['fixed_cps_reward']
DIM = {'3d': 28, 'aero': 38}
PPO_KW = dict(custom_objects={'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0,
                              'clip_range': lambda _: 0.2, 'clip_range_vf': None})
# Medium development cases: seed namespaces disjoint from Easy validation (51x/61x) and Hard (222x-253x).
MEDIUM_DEV_BASE = {'3d': (3320000000, 3620000000), 'aero': (3330000000, 3630000000)}
TRAIN_NOISE_SEED = {'3d': 1951000000, 'aero': 1952000000}
EVAL_NOISE_SEED = {'3d': 1970000000, 'aero': 1971000000}
DURATIONS = (1, 5, 10, 20)
GROUPS = ('obs', 'actions', 'values', 'memory', 'switch_rate')
MAX_STEPS = 2000


def medium_dev_cases(domain, n):
    s, r = MEDIUM_DEV_BASE[domain]
    return [dict(id=f'medium_dev_{domain}_{i:04d}', case_id=i, domain=domain, band='medium',
                 scenario_seed=s + i, reset_seed=r + i) for i in range(n)]


def hard_cases(domain):
    cases = [c for c in json.loads((CODE / 'hard_cases.json').read_text()) if c['domain'] == domain]
    assert len(cases) == 1000
    return cases


def c16_cases(domain):
    out = []
    for i in range(16):
        cell = f'C{i:02d}'; rows = json.loads((HERE / 'banks' / domain / f'{cell}.json').read_text())
        assert len(rows) == 1000
        for r in rows:
            r = dict(r); r['cell'] = cell
            r.setdefault('domain', domain)  # common-split rows (C00, C15) carry no domain field; it is the bank directory
            assert r['domain'] == domain; out.append(r)
    return out


class Shape(gym.Env):
    def __init__(self, dim, space=None):
        self.observation_space = spaces.Box(-np.inf, np.inf, (dim,), np.float32)
        self.action_space = space if space is not None else spaces.Box(-1., 1., (2,), np.float32)


class Expert:
    def __init__(self, path, domain, algo='PPO'):
        d = Path(path); self.algo = algo
        self.norm = VecNormalize.load(str(d / 'vecnormalize.pkl'), DummyVecEnv([lambda: Shape(DIM[domain])]))
        self.norm.training = False; self.norm.norm_reward = False
        if algo == 'PPO':
            self.model = PPO.load(str(d / 'model.zip'), device='cpu', **PPO_KW)
        else:
            import stable_baselines3 as sb
            assert algo in ('TD3', 'SAC'), algo
            self.model = getattr(sb, algo).load(str(d / 'model.zip'), device='cpu')
        self.model.policy.set_training_mode(False)

    def _x(self, obs):
        return self.norm.normalize_obs(np.asarray(obs, dtype=np.float32)[None, :])

    def act(self, obs):
        return self.model.predict(self._x(obs), deterministic=True)[0][0]

    def act_value(self, obs):
        x = self._x(obs)
        a = self.model.predict(x, deterministic=True)[0][0]
        with torch.no_grad():
            xt = torch.as_tensor(x).float()
            if self.algo == 'PPO':
                v = float(self.model.policy.predict_values(xt)[0, 0])
            else:
                at = torch.as_tensor(self.model.policy.scale_action(np.asarray(a, dtype=np.float32))[None, :]).float()
                v = float(self.model.critic.q1_forward(xt, at)[0, 0])
        return a, v


def task_env(domain, band, seed, case=None, opponent='O0'):
    if case is None:
        env = E.make_env(domain, 'pure', band, seed=seed)
    elif case.get('band') == 'mixed':
        assert case['schema_version'] == 'easy-hard-factor16-v1' and case['domain'] == domain and not case['training_allowed']
        env = E.make_env(domain, 'pure', 'easy', seed=case['scenario_seed'], fixed_scenario=deepcopy(case['resolved_scenario']))
        env.rng.bit_generator.state = deepcopy(case['inject_rng_state'])
    else:
        env = E.make_env(domain, 'pure', case['band'], seed=0)
        env.rng = np.random.default_rng(case['scenario_seed'])
    for k, v in FIXED[domain].items(): setattr(env.unwrapped.core.p, k, v)
    if opponent and opponent != 'O0': OPP.install(env, domain, opponent)
    return env


def structural(core, domain):
    p = core.p
    return np.array([p.a_max_ey, p.a_max_ez] if domain == '3d' else [p.a_struct_ey, p.a_struct_ez], dtype=float)


def full_command(core, a, domain, s):
    a = np.clip(np.asarray(a, dtype=float), -1., 1.)
    return np.clip(command(core, a, domain)['command_before_limits'] / s, -1., 1.)


def input_groups(cfg):
    g = tuple(cfg['inputs'])
    assert set(g) <= set(GROUPS) and g == tuple(x for x in GROUPS if x in g), g
    return g


def gate_dim(domain, k, groups):
    size = dict(obs=DIM[domain], actions=2 * k + 2 * (k - 1), values=2 * k - 1, memory=k + 1, switch_rate=1)
    return sum(size[x] for x in groups)


def action_space(cfg, k):
    m = cfg.get('method', 'discrete')
    if m == 'soft_moe': return spaces.Box(-1., 1., (1,), np.float32)
    if m == 'duration': return spaces.Discrete(k * len(DURATIONS))
    assert m == 'discrete', m
    return spaces.Discrete(k)


class GateEnv(gym.Env):
    """One decision drives `period` (or the chosen duration of) physical steps.

    Option memory e(z_{t-1}): one-hot of the previous expert (zeros before the first decision);
    d_t/D: consecutive decisions on that expert / D, D = ceil(2000/period); rho_t = n_sw/max(t,1)."""

    def __init__(self, cfg, band='medium', seed=0, worker=0):
        super().__init__()
        self.cfg = cfg; self.domain = cfg['domain']; self.band = band
        self.method = cfg.get('method', 'discrete'); self.period = int(cfg['period']); self.reward_mode = cfg['reward']
        assert self.reward_mode in ('success', 'neutral', 'hybrid')
        self.groups = input_groups(cfg)
        algos = cfg.get('expert_algos') or ['PPO'] * len(cfg['experts'])
        self.bank = [Expert(p, self.domain, al) for p, al in zip(cfg['experts'], algos)]; self.K = len(self.bank)
        self.D = -(-MAX_STEPS // self.period)
        self.seed0 = seed; self.first = True; self.env = None; self.force_pn = False
        self.train_noise = cfg.get('train_noise', 'N0'); self.train_opponent = cfg.get('train_opponent', 'O0')
        self.train_noise_seed = TRAIN_NOISE_SEED[self.domain] + 100003 * int(cfg['seed']) + 7919 * int(worker)
        self.episode = 0
        self.observation_space = spaces.Box(-np.inf, np.inf, (gate_dim(self.domain, self.K, self.groups),), np.float32)
        self.action_space = action_space(cfg, self.K)

    # one shared measurement per physical step
    def _measure(self):
        self.meas = (NZ.corrupt_observation(self.obs, self.nrng, self.noise) if self.noise != 'N0'
                     else np.asarray(self.obs, dtype=np.float32))

    def _cmd(self, k):
        core = self.env.unwrapped.core
        if self.force_pn: return full_command(core, np.zeros(2), self.domain, self.s)
        return full_command(core, self.bank[k].act(self.meas), self.domain, self.s)

    def features(self):
        core = self.env.unwrapped.core
        av = [e.act_value(self.meas) for e in self.bank]
        self.u = [full_command(core, a, self.domain, self.s) for a, _ in av]
        vs = np.array([v for _, v in av]); self.values = vs
        f = []
        if 'obs' in self.groups: f.append(np.asarray(self.meas, dtype=np.float64))
        if 'actions' in self.groups: f += [*self.u, *[x - self.u[0] for x in self.u[1:]]]
        if 'values' in self.groups: f += [vs, vs[1:] - vs[0]]
        if 'memory' in self.groups:
            e = np.zeros(self.K)
            if self.last is not None: e[self.last] = 1.
            f += [e, [min(self.dwell, self.D) / self.D]]
        if 'switch_rate' in self.groups: f.append([self.switches / max(self.decisions, 1)])
        return np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in f]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        o = options or {}; case = o.get('case')
        if case is not None:  # fixed evaluation case, identical to eval_hard.one_case
            if self.env is not None: self.env.close()
            self.env = task_env(self.domain, None, 0, case, o.get('opponent', 'O0'))
            self.obs, _ = self.env.reset(seed=case['reset_seed'])
            if case.get('band') == 'mixed':
                want = case['resolved_scenario']['difficulty']
            else:
                want = E.sample_scenario(self.domain, case['band'], np.random.default_rng(case['scenario_seed']))['difficulty']
            assert abs(float(self.env.unwrapped.difficulty) - want) < 1e-10
            self.noise = o.get('noise', 'N0')
            self.nrng = NZ.make_noise_rng(o.get('noise_seed', EVAL_NOISE_SEED[self.domain]), o.get('noise_case_id', case['case_id']))
        else:  # training: continuous random stream of the band
            if self.env is None: self.env = task_env(self.domain, self.band, self.seed0, None, self.train_opponent)
            self.obs, _ = self.env.reset(seed=self.seed0 if self.first else None); self.first = False
            self.noise = self.train_noise; self.nrng = NZ.make_noise_rng(self.train_noise_seed, self.episode); self.episode += 1
        self._measure()
        self.s = structural(self.env.unwrapped.core, self.domain)
        self.steps = 0; self.ret = 0.; self.choices = [0] * self.K; self.switches = 0; self.last = None
        self.dwell = 0; self.decisions = 0
        return self.features(), {}

    def step(self, action):
        alpha = None
        if self.method == 'soft_moe':
            alpha = (float(np.clip(np.asarray(action, dtype=float).ravel()[0], -1., 1.)) + 1.) / 2.
            choice = int(alpha >= .5); n = self.period
        elif self.method == 'duration':
            a = int(np.asarray(action).item()); choice = a // len(DURATIONS); n = DURATIONS[a % len(DURATIONS)]
        else:
            choice = int(np.asarray(action).item()); n = self.period
        switched = self.last is not None and choice != self.last
        self.switches += int(switched); self.dwell = self.dwell + 1 if choice == self.last else 1
        self.last = choice; self.decisions += 1
        r_sum = 0.; ticks = 0; done = False
        for tick in range(n):
            if alpha is not None:
                us = self.u if tick == 0 else [self._cmd(k) for k in range(self.K)]
                u = (1. - alpha) * us[0] + alpha * us[1]
            elif self.force_pn:
                u = self._cmd(choice)
            else:
                u = self.u[choice] if tick == 0 else self._cmd(choice)
            self.obs, r, term, trunc, info = self.env.step(np.asarray(u, dtype=np.float32))
            self._measure()
            r_sum += float(r); ticks += 1; self.steps += 1
            done = bool(term or trunc)
            if done: break
            assert self.steps <= MAX_STEPS
        self.ret += r_sum; self.choices[choice] += ticks
        success = bool(info.get('done_goal', False))
        term_r = (1. if success else -1.) if done else 0.
        reward = {'success': term_r, 'neutral': r_sum, 'hybrid': .2 * r_sum + 500. * term_r}[self.reward_mode]
        out = dict(ticks=ticks, choice=choice)
        if done:
            flags = [k[5:] for k, v in info.items() if k.startswith('done_') and bool(v)]
            out['gate_episode'] = dict(success=int(success), flag=(flags or ['?'])[0], steps=self.steps, ret=self.ret,
                                       expert_steps=list(self.choices), switches=self.switches, decisions=self.decisions)
        return self.features(), float(reward), done, False, out

    def close(self):
        if self.env is not None: self.env.close()


def make_train_env(cfg, index):
    from stable_baselines3.common.monitor import Monitor
    seed = 1_000_003 * (cfg['seed'] + 1) + 7919 * index + (17 if cfg['domain'] == 'aero' else 0)
    return Monitor(GateEnv(cfg, cfg['train_band'], seed, index))


# ---------------- evaluation workers ----------------
_G = None; _CHOOSE = None; _HOLD = False


def load_chooser(cfg, path, env):
    d = Path(path)
    norm = VecNormalize.load(str(d / 'vecnormalize.pkl'), DummyVecEnv([lambda: Shape(env.observation_space.shape[0], env.action_space)]))
    norm.training = False; norm.norm_reward = False
    if cfg.get('learner', 'ppo') == 'dqn':
        model = DQN.load(str(d / 'model.zip'), device='cpu', custom_objects={'learning_rate': 0.0, 'lr_schedule': lambda _: 0.0, 'exploration_schedule': lambda _: 0.0})
    else:
        model = PPO.load(str(d / 'model.zip'), device='cpu', **PPO_KW)
    model.policy.set_training_mode(False)
    return lambda f: model.predict(norm.normalize_obs(f[None, :]), deterministic=True)[0][0]


def init_eval(cfg, chooser, hold=False):
    """chooser: 'fixed:<k>', 'pn' (residual 0, i.e. PN only), 'blend:<alpha>' (fixed action fusion,
    alpha = weight of expert 1), or a gate checkpoint directory (model.zip + vecnormalize.pkl)."""
    global _G, _CHOOSE, _HOLD
    torch.set_num_threads(1); _HOLD = bool(hold)
    if chooser.startswith('blend:'):
        cfg = dict(cfg, method='soft_moe'); a = 2. * float(chooser[6:]) - 1.
        _G = GateEnv(cfg, 'medium', 0, 0); _CHOOSE = lambda f: np.array([a], dtype=np.float32)
    elif chooser.startswith('fixed:') or chooser == 'pn':
        # fixed experts / PN must not be decoded through soft_moe (alpha) or duration (choice, hold) action spaces
        _G = GateEnv(dict(cfg, method='discrete'), 'medium', 0, 0)
        if chooser.startswith('fixed:'):
            k = int(chooser[6:]); _CHOOSE = lambda f: k
        else:
            _G.force_pn = True; _CHOOSE = lambda f: 0
    elif chooser.startswith('offline:'):  # offline:<bc|tree|mc1|mcvote|mcboot>:<offline dir>; cfg = the teacher's config
        import offline_policies as OP
        _, kind, path = chooser.split(':', 2)
        _G = GateEnv(dict(cfg, method='discrete'), 'medium', 0, 0); _CHOOSE = OP.load(kind, path)
    else:
        _G = GateEnv(cfg, 'medium', 0, 0); _CHOOSE = load_chooser(cfg, chooser, _G)


def eval_case(item):
    case, opts = item
    f, _ = _G.reset(options=dict(case=case, **opts)); v0 = _G.values.tolist(); c0 = None
    while True:
        c = _CHOOSE(f) if (c0 is None or not _HOLD) else c0
        if c0 is None: c0 = c
        f, _, done, _, info = _G.step(c)
        if done: break
    first = c0.tolist() if isinstance(c0, np.ndarray) else int(c0)
    return dict(case_id=case['case_id'], cell=case.get('cell'), first_choice=first, v0=v0, **info['gate_episode'])


def evaluate(cfg, chooser, cases, workers, opts=None, hold=False, per_case_opts=None):
    import multiprocessing as mp
    items = [(c, dict(opts or {}, **((per_case_opts or {}).get(i, {})))) for i, c in enumerate(cases)]
    with mp.get_context('forkserver').Pool(workers, initializer=init_eval, initargs=(cfg, str(chooser), hold)) as pool:
        rows = pool.map(eval_case, items, chunksize=2)
    n = len(rows); s = sum(r['success'] for r in rows); steps = sum(r['steps'] for r in rows)
    share = [sum(r['expert_steps'][k] for r in rows) / max(1, steps) for k in range(len(cfg['experts']))]
    return dict(chooser=str(chooser), hold=bool(hold), cases=n, success=s, success_rate=s / n,
                mean_raw_return=float(np.mean([r['ret'] for r in rows])), expert_step_share=share,
                mean_switches=float(np.mean([r['switches'] for r in rows])), rows=rows)
