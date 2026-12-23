"""Task-difficulty curriculum for Easy experts.  The reward is NOT changed (outcome-only stays outcome-only).

One level kappa in [0, 1] moves the Easy scenario sampler from an easy start to the true Easy band:
  goal distance   gx  x (gx0 + (1-gx0) kappa)
  yaw offset      yaw x (yaw0 + (1-yaw0) kappa)
  pursuer speed   difficulty x (diff0 + (1-diff0) kappa)
  goal radius     goal_r0 (goal_r1/goal_r0)^kappa   (log-linear; exactly goal_r1 = 20 m at kappa = 1)
At kappa = 1 the sampler, its RNG draws and the goal radius are identical to the standard Easy env.
kappa is raised by the trainer (train_cur.py) from the training success rate; validation always uses true Easy.
"""
from envs import ExpertEnv, E
from stable_baselines3.common.monitor import Monitor

CUR_DEFAULT = dict(goal_r0=1000., goal_r1=20., gx0=0.1, yaw0=0.0, diff0=1.0,
                   threshold=0.5, step=0.05, window=200, min_episodes=100)


def level_params(cfg, k):
    lerp = lambda a: a + (1. - a) * k
    r = cfg['goal_r1'] if k >= 1. else cfg['goal_r0'] * (cfg['goal_r1'] / cfg['goal_r0']) ** k
    return dict(goal_r=float(r), gx=lerp(cfg['gx0']), yaw=lerp(cfg['yaw0']), diff=lerp(cfg['diff0']))


class CurriculumExpertEnv(ExpertEnv):
    def __init__(self, cfg, domain, reward_id, structure, seed, trace=False):
        super().__init__(domain, reward_id, structure, seed, trace)
        self.cur = dict(cfg); self.kappa = 0.

    def set_curriculum(self, k):
        self.kappa = float(min(max(k, 0.), 1.)); return self.kappa

    def reset(self, *, seed=None, options=None):
        self.episode_terms = {}; self.episode_outcome = 0.; self.episode_selected = {}
        se = self.env  # make_env's ScenarioEnv; replicate its reset with scaled geometry
        se.env.reset(seed=seed)
        sc = E.sample_scenario(self.domain, se.band, se.rng); q = level_params(self.cur, self.kappa)
        if self.kappa < 1.:
            sc['gx'] *= q['gx']; sc['yaw'] *= q['yaw']; sc['difficulty'] *= q['diff']
        obs = se._inject(sc)
        self.base.set_goal_r(q['goal_r'])
        return obs, {'curriculum_level': self.kappa}


def cur_factory(cfg, domain, reward_id, structure, seed, trace=False):
    return Monitor(CurriculumExpertEnv(cfg, domain, reward_id, structure, seed, trace))
