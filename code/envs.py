"""Easy-only reward/control cross product; immutable base physics."""
from functools import partial
import importlib.util,json,sys
from pathlib import Path
import gymnasium as gym
import numpy as np
from stable_baselines3.common.monitor import Monitor
from pn_control import command,PN_CONFIG
from reward_trace import instrument

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('reward_pool_frozen_base',HERE/'source/sns_base_env.py')
E=importlib.util.module_from_spec(spec);sys.modules[spec.name]=E;spec.loader.exec_module(E)
E.SRC=str(HERE/'source/env')
CATALOG=json.loads((HERE/'reward_candidates.json').read_text())
# Every label reward_trace can assign to a native reward addition (danger_w_* never fires).
KNOWN_TERMS={'R_GOAL','R_CAUGHT','R_OOB','R_CRASH','R_TIMEOUT','goal_time_w','timeout_dist_w',
    'step_cost','progress_w','align_w','los_rate_goal_w','centerline_y_w','centerline_z_w',
    'safety_w','danger_dist_penalty_w_p1','danger_dist_penalty_w_p2','danger_w_p1','danger_w_p2',
    'ctrl_cost','jerk_cost_w','full_input_quadratic','aero_sat_cost','energy_cost'}


class ExpertEnv(gym.Wrapper):
    def __init__(self,domain,reward_id,structure,seed,trace=False):
        assert domain in ('3d','aero') and structure in ('direct','pn_residual')
        super().__init__(E.make_env(domain,'pure','easy',seed=seed))
        self.domain=domain;self.structure=structure;self.trace=trace
        self.base=self.env.unwrapped;self.core=self.base.core
        entry=next(r for r in CATALOG['domains'][domain]['rewards'] if r['id']==reward_id)
        self.weights=entry['reward_weights']
        # 'native': the environment's own reward (terminal + all per-step process terms).
        # 'outcome': same physics and parameters, reward replaced by the terminal outcome only
        #            (goal +R_GOAL, caught -R_CAUGHT, out-of-bounds -R_OOB, crash -R_CRASH,
        #            timeout -R_TIMEOUT, otherwise 0). Needed because one control penalty
        #            (0.01*(uy^2+uz^2)) is hard-coded and cannot be zeroed through weights.
        # 'terms':   same physics and parameters, reward = sum of the selected native reward
        #            additions (labels from reward_trace), each computed by the original code.
        self.reward_mode=entry.get('reward_mode','native')
        assert self.reward_mode in ('native','outcome','terms'),self.reward_mode
        self.term_set=set(entry.get('terms',[]))
        assert self.reward_mode!='terms' or (self.term_set and self.term_set<=KNOWN_TERMS),self.term_set
        self.instrumented=trace or self.reward_mode=='terms'
        assert self.base.params is self.core.p
        for key,value in self.weights.items():
            assert hasattr(self.core.p,key),key
            setattr(self.core.p,key,value)
        self.structural=np.array([self.core.p.a_max_ey,self.core.p.a_max_ez] if domain=='3d'
            else [self.core.p.a_struct_ey,self.core.p.a_struct_ez],dtype=float)
        if self.instrumented:
            instrument(self.core,'reward');instrument(self.base,'r')
        self.episode_terms={};self.episode_outcome=0.;self.episode_selected={}

    def reset(self,**kwargs):
        self.episode_terms={};self.episode_outcome=0.;self.episode_selected={}
        return self.env.reset(**kwargs)

    def outcome_reward(self,info):
        w=self.weights
        if info.get('done_oob'):return -float(w['R_OOB'])
        if info.get('done_crash'):return -float(w['R_CRASH'])
        if info.get('done_goal'):return float(w['R_GOAL'])
        if info.get('done_caught'):return -float(w['R_CAUGHT'])
        if info.get('done_timeout'):return -float(w['R_TIMEOUT'])
        return 0.

    def step(self,action):
        action=np.clip(np.asarray(action,dtype=float).reshape(2),-1.,1.)
        if self.structure=='pn_residual':
            d=command(self.core,action,self.domain)
            full=np.clip(d['command_before_limits']/self.structural,-1.,1.).astype(np.float32)
            pn_sat=float(np.any(np.abs(d['pn_raw'])>PN_CONFIG[self.domain]['pn_clip_ratio']*d['limits']+1e-6))
            command_sat=float(np.any(np.abs(d['command_before_limits'])>d['limits']+1e-6))
            residual_l2=float(np.dot(action,action))
        else:
            full=action.astype(np.float32);pn_sat=0.;command_sat=float(np.any(np.abs(full)>=.999));residual_l2=0.
        if self.instrumented:self.core._audit_reward_terms={};self.base._audit_reward_terms={}
        obs,reward,term,trunc,info=self.env.step(full)
        info.update(pn_residual_l2=residual_l2,pn_saturated=pn_sat,command_saturated=command_sat,
            complete_action_l2=float(np.dot(full,full)))
        if self.instrumented:
            terms={}
            for values in (self.core._audit_reward_terms,self.base._audit_reward_terms):
                for key,value in values.items():terms[key]=terms.get(key,0.)+value
            assert set(terms)<=KNOWN_TERMS,set(terms)-KNOWN_TERMS
            np.testing.assert_allclose(sum(terms.values()),reward,rtol=1e-9,atol=1e-7)
            if self.trace:
                for key,value in terms.items():self.episode_terms[key]=self.episode_terms.get(key,0.)+value
        if self.reward_mode=='outcome':
            info['native_reward']=float(reward)
            reward=self.outcome_reward(info);self.episode_outcome+=reward
            if self.trace and (term or trunc):
                info['reward_terms_episode']={'outcome':self.episode_outcome}
                info['native_terms_episode']=dict(self.episode_terms)
        elif self.reward_mode=='terms':
            info['native_reward']=float(reward)
            reward=float(sum(v for k,v in terms.items() if k in self.term_set))
            if self.trace:
                for k,v in terms.items():
                    if k in self.term_set:self.episode_selected[k]=self.episode_selected.get(k,0.)+v
                if term or trunc:
                    info['reward_terms_episode']=dict(self.episode_selected)
                    info['native_terms_episode']=dict(self.episode_terms)
        elif self.trace and (term or trunc):
            info['reward_terms_episode']=dict(self.episode_terms)
        return obs,reward,term,trunc,info


def factory(domain,reward_id,structure,seed,trace=False):
    return Monitor(ExpertEnv(domain,reward_id,structure,seed,trace))


def initial_hash(env):
    base=env.unwrapped;core=base.core
    state={'e_pos':core.e_pos.tolist(),'p_pos':core.p_pos.tolist(),'theta_e':float(core.theta_e),
        'psi_e':float(core.psi_e),'theta_p':core.theta_p.tolist(),'psi_p':core.psi_p.tolist(),
        'goal_pos':list(core.p.goal_pos),'difficulty':float(base.difficulty),
        'v_e':float(getattr(core,'v_e',getattr(core.p,'v_e',0.))),'v_p':np.asarray(getattr(core,'v_p',[])).tolist()}
    import hashlib
    return hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()


class ValidationEnv(gym.Env):
    def __init__(self,domain,reward_id,structure,cases):
        self.domain=domain;self.reward_id=reward_id;self.structure=structure;self.cases=cases
        self.cursor=0;self.active=False
        self.env=ExpertEnv(domain,reward_id,structure,cases[0]['scenario_seed'],trace=True)
        self.observation_space=self.env.observation_space;self.action_space=self.env.action_space
        self.last_obs=np.zeros(self.observation_space.shape,np.float32)

    def rewind(self):self.cursor=0;self.active=False
    def reset(self,*,seed=None,options=None):
        if self.cursor>=len(self.cases):
            self.active=False;return self.last_obs.copy(),{}
        self.case=self.cases[self.cursor];self.cursor+=1;self.active=True
        self.env.close();self.env=ExpertEnv(self.domain,self.reward_id,self.structure,self.case['scenario_seed'],trace=True)
        obs,info=self.env.reset(seed=self.case['reset_seed']);self.case_hash=initial_hash(self.env)
        self.total_reward=0.;self.steps=0;self.last_obs=obs.copy()
        return obs,info
    def step(self,action):
        if not self.active:return self.last_obs.copy(),0.,False,False,{}
        obs,r,t,tr,info=self.env.step(action);self.total_reward+=r;self.steps+=1;self.last_obs=obs.copy()
        if t or tr:info.update(validation_case_id=self.case['id'],validation_initial_hash=self.case_hash,
            validation_raw_return=self.total_reward,validation_physical_steps=self.steps)
        return obs,r,t,tr,info
    def close(self):self.env.close()


def validation_factory(domain,reward_id,structure,cases):return ValidationEnv(domain,reward_id,structure,cases)
