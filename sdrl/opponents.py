"""Alternative pursuer commands with original integration, clipping and physics."""
import inspect, textwrap, types, math
import numpy as np
GROUPS={'O0':['PN3','PN3'],'O1':['PN4','PN4'],'O2':['PN5','PN5'],
        'O3':['PP','PP'],'O4':['LEAD','LEAD'],'O5':['APN','APN'],
        'O6a':['PN3','PP'],'O6b':['PP','PN3'],
        # remaining configurations of the 14-condition table (same rates() laws, per-pursuer mix)
        'PN1':['PN1','PN1'],'PN2':['PN2','PN2'],'PN4_PP':['PN4','PP'],'PP_PN4':['PP','PN4'],
        'PN5_PP':['PN5','PP'],'PP_PN5':['PP','PN5']}

def rates(self,k,domain,th,ps,relative,ve,vp):
    mode=GROUPS[self._overnight_opponent][k]
    if mode.startswith('PN'):return float(mode[2:])*th,float(mode[2:])*ps
    if domain=='3d':
        pitch=lambda r:math.atan2(float(r[1]),max(1e-9,math.hypot(float(r[0]),float(r[2]))))
        yaw=lambda r:math.atan2(-float(r[2]),float(r[0]))
    else:
        pitch=lambda r:math.atan2(float(r[2]),max(1e-9,math.hypot(float(r[0]),float(r[1]))))
        yaw=lambda r:math.atan2(float(r[1]),float(r[0]))
    wrap=lambda x:(x+math.pi)%(2*math.pi)-math.pi
    if mode in ('PP','LEAD'):
        target=np.asarray(relative,dtype=np.float64)+(np.asarray(ve)*1.0 if mode=='LEAD' else 0.)
        return wrap(pitch(target)-float(self.theta_p[k]))/.5,wrap(yaw(target)-float(self.psi_p[k]))/.5
    # APN uses a finite difference of true target velocity; privileged permission is explicit.
    prev=self._overnight_previous_ve.get(k)
    self._overnight_previous_ve[k]=np.asarray(ve,dtype=np.float64).copy()
    acc=np.zeros(3) if prev is None else (np.asarray(ve)-prev)/self.p.dt
    theta=float(self.theta_p[k]);psi=float(self.psi_p[k]);ct=max(1e-6,math.cos(theta))
    if domain=='3d':
        et=np.array([-math.sin(theta)*math.cos(psi),math.cos(theta),math.sin(theta)*math.sin(psi)])
        ep=np.array([-math.sin(psi),0.,-math.cos(psi)])
    else:
        et=np.array([-math.sin(theta)*math.cos(psi),-math.sin(theta)*math.sin(psi),math.cos(theta)])
        ep=np.array([-math.sin(psi),math.cos(psi),0.])
    return 3.*th+.5*float(np.dot(acc,et))/max(vp,1e-6),3.*ps+.5*float(np.dot(acc,ep))/max(vp*ct,1e-6)

def install(env,domain,group):
    assert group in GROUPS
    core=env.unwrapped.core;cls=type(core)
    original=cls.step
    source=textwrap.dedent(inspect.getsource(original))
    if domain=='3d':
        old='th_rate_cmd = N_pursuer * th_los_rate\n        ps_rate_cmd = N_pursuer * ps_los_rate'
        new="if self._overnight_opponent == 'O0':\n            th_rate_cmd = N_pursuer * th_los_rate\n            ps_rate_cmd = N_pursuer * ps_los_rate\n        else:\n            th_rate_cmd, ps_rate_cmd = self._overnight_rates(k, '3d', th_los_rate, ps_los_rate, np.array([dx,dy,dz]), ve_vec, v_p)"
    else:
        old='ay_p_raw = 3.0 * th_los_rate_p * vp\n        az_p_raw = -3.0 * ps_los_rate_p * vp * max(1e-6, math.cos(float(self.theta_p[k])))'
        new="if self._overnight_opponent == 'O0':\n            ay_p_raw = 3.0 * th_los_rate_p * vp\n            az_p_raw = -3.0 * ps_los_rate_p * vp * max(1e-6, math.cos(float(self.theta_p[k])))\n        else:\n            th_cmd, ps_cmd = self._overnight_rates(k, 'aero', th_los_rate_p, ps_los_rate_p, rel_pos, ve_vec_current, vp)\n            ay_p_raw = th_cmd * vp\n            az_p_raw = -ps_cmd * vp * max(1e-6, math.cos(float(self.theta_p[k])))"
    assert source.count(old)==1,'Frozen opponent patch target changed'
    source=source.replace(old,new)
    namespace=dict(original.__globals__);exec(compile(source,'<overnight_opponent_adapter>','exec'),namespace)
    core.step=types.MethodType(namespace['step'],core)
    core._overnight_rates=types.MethodType(rates,core)
    core._overnight_opponent=group;core._overnight_previous_ve={}
