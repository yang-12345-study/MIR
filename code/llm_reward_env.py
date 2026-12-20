"""Replace the environment reward by an LLM-written function (Eureka-style).

The candidate source must define
    compute_reward(s, prev, a) -> (float, dict)
where s / prev are state dicts (see STATE_DOC) after / before the step and a is the
complete normalized command [uy, uz]. Success, termination and physics are untouched.
"""
import ast, json, math, os
import numpy as np
import gymnasium as gym

STATE_DOC = """State dict s (prev is the same dict one physical step earlier; at the first step prev is the reset state):
  step (int), max_steps (int), dt (s)
  e_pos (np.array[3], evader position, m), p_pos (np.array[2,3], two pursuers), goal_pos (np.array[3])
  d_goal, d1, d2, dmin (m)          distances evader-goal / evader-pursuer1 / -pursuer2 / min
  theta_e, psi_e (rad)              evader flight-path pitch and heading
  a_ey, a_ez (m/s^2)                realized evader lateral / normal acceleration (first-order lag)
  a_max_y, a_max_z (m/s^2)          acceleration limits
  v_e, v_p (m/s)                    evader speed, pursuer speed (3d: nominal pursuer base speed)
  goal_r, capture_r, bound_r, scale (m)
  altitude (m), cruise_h (m)        aero domain only (altitude = e_pos[2]; crash when altitude < 0); 3d: altitude = e_pos[2], cruise_h = 0
  goal, caught, oob, timeout, crash (bool)  events of this step (episode ends on any of them)
Action a: np.array[2], complete normalized command in [-1, 1] actually sent to the airframe.
Episode success is goal only. Pursuers use proportional navigation (N=3).
"""

FORBIDDEN = {'import', 'open', 'exec', 'eval', 'compile', 'globals', 'locals', 'getattr', 'setattr', 'delattr', 'input', 'os', 'sys', 'subprocess', 'breakpoint'}


def check_source(src):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)): raise ValueError('imports are not allowed')
        if isinstance(node, ast.Attribute) and node.attr.startswith('__'): raise ValueError('dunder attribute')
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN or node.id.startswith('__')): raise ValueError(f'forbidden name {node.id}')
    if not any(isinstance(n, ast.FunctionDef) and n.name == 'compute_reward' for n in tree.body): raise ValueError('compute_reward not defined')


SAFE_BUILTINS = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k) for k in
                 ('abs', 'min', 'max', 'float', 'int', 'bool', 'len', 'range', 'sum', 'round', 'pow', 'dict', 'list', 'tuple', 'zip', 'enumerate', 'isinstance')}


def load_fn(src):
    check_source(src)
    ns = {'__builtins__': SAFE_BUILTINS, 'np': np, 'math': math}
    exec(compile(src, '<llm_reward>', 'exec'), ns)
    return ns['compute_reward']


def _snap(c, p, info, steps, max_steps):
    e = np.array(c.e_pos, dtype=float); pp = np.array(c.p_pos, dtype=float); g = np.array(p.goal_pos, dtype=float)
    d1 = float(np.linalg.norm(e - pp[0])); d2 = float(np.linalg.norm(e - pp[1]))
    s = dict(step=steps, max_steps=max_steps, dt=float(p.dt), e_pos=e, p_pos=pp, goal_pos=g,
             d_goal=float(np.linalg.norm(e - g)), d1=d1, d2=d2, dmin=min(d1, d2),
             theta_e=float(c.theta_e), psi_e=float(c.psi_e), a_ey=float(c.a_ey), a_ez=float(c.a_ez),
             a_max_y=float(getattr(p, 'a_struct_ey', getattr(p, 'a_max_ey', 0.))),
             a_max_z=float(getattr(p, 'a_struct_ez', getattr(p, 'a_max_ez', 0.))),
             v_e=float(p.v_e) if hasattr(p, 'v_e') else float(np.linalg.norm(getattr(c, 'v_e', 0.))),
             v_p=float(np.mean(c.v_p)) if hasattr(c, 'v_p') else float(getattr(p, 'v_p_base', 0.)) * float(getattr(c, 'difficulty', 1.)),
             goal_r=float(p.goal_r), capture_r=float(p.capture_r), bound_r=float(p.bound_r), scale=float(p.scale),
             altitude=float(e[2]), cruise_h=float(getattr(p, 'cruise_h', 0.)))
    for k in ('goal', 'caught', 'oob', 'timeout', 'crash'): s[k] = bool(info.get('done_' + k, False))
    if 'd_goal' in info:  # use the environment's own distances (same values the native reward uses)
        for k in ('d_goal', 'd1', 'd2'): s[k] = float(info[k])
        s['dmin'] = float(info.get('dmin', min(s['d1'], s['d2'])))
    return s


class LLMRewardEnv(gym.Wrapper):
    """Wraps ExpertEnv; replaces its reward with compute_reward. Logs episode summaries (worker 0)."""

    def __init__(self, env, src, log_path=None, max_steps=2000):
        super().__init__(env); self.fn = load_fn(src); self.log_path = log_path; self.max_steps = max_steps
        self.errors = 0

    def reset(self, **kw):
        obs, info = self.env.reset(**kw); c = self.env.unwrapped.core
        self.steps = 0; self.prev = _snap(c, c.p, {}, 0, self.max_steps); self.ep = {}; self.ep_r = 0.
        return obs, info

    def step(self, action):
        obs, r_env, term, trunc, info = self.env.step(action); self.steps += 1
        c = self.env.unwrapped.core
        if trunc and not term and not info.get('done_oob', False): info.setdefault('done_timeout', True)
        s = _snap(c, c.p, info, self.steps, self.max_steps)
        a = np.array([info.get('uy', 0.), info.get('uz', 0.)], dtype=float)
        try:
            out = self.fn(s, self.prev, a)
            r, comp = (out if isinstance(out, tuple) else (out, {}))
            r = float(r)
            if not math.isfinite(r): raise ValueError('non-finite reward')
        except Exception:
            self.errors += 1; r, comp = 0., {}
        r = float(np.clip(r, -1e4, 1e4)); self.prev = s; self.ep_r += r
        for k, v in (comp or {}).items():
            try: self.ep[k] = self.ep.get(k, 0.) + float(v)
            except Exception: pass
        info['llm_reward'] = r
        if (term or trunc) and self.log_path:
            flag = next((k for k in ('goal', 'caught', 'oob', 'crash', 'timeout') if s[k]), 'other')
            with open(self.log_path, 'a') as f:
                f.write(json.dumps(dict(steps=self.steps, ret=self.ep_r, end=flag, errors=self.errors,
                                        comp={k: round(v, 4) for k, v in self.ep.items()})) + '\n')
        return obs, r, term, trunc, info
