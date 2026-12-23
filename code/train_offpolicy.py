"""SAC/TD3 Easy expert, same env wrapper, rewards, validation cases and selection rule as train.py (PPO)."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import argparse,copy,csv,hashlib,json,signal,shutil,time,traceback
from datetime import datetime,timezone
from functools import partial
from pathlib import Path
import numpy as np
import torch,gymnasium,stable_baselines3
from stable_baselines3 import SAC,TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import SubprocVecEnv,VecNormalize
from envs import factory,validation_factory,CATALOG,PN_CONFIG
from validate import evaluate

HERE=Path(__file__).resolve().parent
from stable_baselines3.common.vec_env import VecEnvWrapper
class RewardScale(VecEnvWrapper):
    def __init__(self,venv,k):super().__init__(venv);self.k=k
    def reset(self):return self.venv.reset()
    def step_wait(self):
        o,r,d,i=self.venv.step_wait();return o,r*self.k,d,i

def stamp():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,obj):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def run(args):
    torch.set_num_threads(1)
    if args.device!='cpu':assert torch.cuda.is_available(),'Requested CUDA unavailable'
    baseline=json.loads((HERE/'source/original_config.json').read_text())[args.domain]['ppo']
    budget=args.budget;checkpoint_interval=500000;validation_interval=args.validation_interval
    case_source=HERE/'reserved_validation_cases.json';nval_cases=256
    if args.smoke:
        budget=4096;checkpoint_interval=2048;validation_interval=2048;case_source=HERE/'development_cases.json';nval_cases=2
    cases=[c for c in json.loads(case_source.read_text()) if c['domain']==args.domain][:nval_cases]
    assert len(cases)==nval_cases and all(c['band']=='easy' for c in cases)
    case_hash=hashlib.sha256(json.dumps(cases,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    expert_id=f'{args.domain}_{args.reward_id}_{args.structure}'
    algo={'SAC':SAC,'TD3':TD3}[args.algo]
    hp=dict(learning_rate=args.lr,buffer_size=1_000_000,learning_starts=args.learning_starts if not args.smoke else 256,
        batch_size=256,tau=0.005,gamma=args.gamma if args.gamma else baseline['gamma'],train_freq=1,gradient_steps=args.gradient_steps,
        policy_kwargs={'net_arch':{'pi':[256,256],'qf':[256,256]}})
    if args.algo=='TD3':hp.update(policy_delay=2,target_policy_noise=0.2,target_noise_clip=0.5)
    else:hp.update(ent_coef='auto')
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'checkpoints').mkdir();(out/'validation').mkdir()
    started=time.monotonic();norm=None;val=None;model=None;logfile=None;vfile=None
    def state(phase,**extra):
        write(out/'state.json',dict(expert_id=expert_id,algorithm=args.algo,seed=args.seed,phase=phase,updated_at_utc=stamp(),
            pid=os.getpid(),requested_steps=budget,physical_steps=model.num_timesteps if model is not None else 0,
            workers=args.workers,device=args.device,wall_s=round(time.monotonic()-started,2),smoke_only=args.smoke,**extra))
    def interrupt(signum,frame):raise KeyboardInterrupt('Signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupt)
    state('initializing')
    try:
        weights=next(r['reward_weights'] for r in CATALOG['domains'][args.domain]['rewards'] if r['id']==args.reward_id)
        metadata=dict(expert_id=expert_id,domain=args.domain,reward_id=args.reward_id,action_structure=args.structure,
            algorithm=args.algo,initialization='random',seed=args.seed,requested_physical_steps=budget,
            step_unit='sum of all physical environment transitions across workers',
            train_band='easy',validation_band='easy',validation_cases=len(cases),
            validation_case_manifest_sha256=case_hash,workers=args.workers,hyperparameters=hp,
            action_noise=dict(type='normal',sigma=args.action_noise) if args.algo=='TD3' else None,
            update_to_data=args.gradient_steps/args.workers,device=args.device,torch_threads=1,
            reward_weights=weights,pn=PN_CONFIG[args.domain] if args.structure=='pn_residual' else None,
            physics='unchanged original frozen 3d/aero environment; identical ExpertEnv wrapper to PPO pool',
            normalizer=dict(norm_obs=True,norm_reward=bool(args.norm_reward),clip_obs=10.,clip_reward=10.,gamma=.99,epsilon=1e-8),reward_scale=args.reward_scale,
            checkpoint_interval=checkpoint_interval,validation_interval=validation_interval,
            selection='highest independent Easy success count; earlier checkpoint breaks ties (same as PPO pool)',
            medium_hard_used=False,smoke_only=args.smoke,
            runtime_versions=dict(torch=torch.__version__,gymnasium=gymnasium.__version__,
                stable_baselines3=stable_baselines3.__version__,numpy=np.__version__),created_at_utc=stamp())
        write(out/'config.json',metadata);write(out/'validation_cases.json',cases)
        source_files=list(HERE.glob('*.py'))+list((HERE/'source').rglob('*.py'))+[HERE/'source/original_config.json',HERE/'reward_candidates.json',case_source]
        write(out/'source_manifest.json',{p.relative_to(HERE).as_posix():sha(p) for p in sorted(source_files)})
        raw=SubprocVecEnv([partial(factory,args.domain,args.reward_id,args.structure,args.seed*100000+1000*i,i==0)
            for i in range(args.workers)],start_method='fork')
        if args.reward_scale!=1.0:raw=RewardScale(raw,args.reward_scale)
        norm=VecNormalize(raw,**metadata['normalizer'])
        kw=dict(hp)
        if args.algo=='TD3':kw['action_noise']=NormalActionNoise(np.zeros(2),args.action_noise*np.ones(2))
        model=algo('MlpPolicy',norm,seed=args.seed,device=args.device,verbose=0,**kw)
        assert model.observation_space.shape==(28 if args.domain=='3d' else 38,) and model.action_space.shape==(2,)
        if not args.benchmark:
            nval=min(4,len(cases))
            val=SubprocVecEnv([partial(validation_factory,args.domain,args.reward_id,args.structure,cases[i::nval])
                for i in range(nval)],start_method='fork')
        logfile=(out/'training.csv').open('w',newline='');writer=csv.writer(logfile)
        writer.writerow(['physical_steps','wall_s','steps_per_second','raw_episode_reward_mean','episode_length_mean',
            'train_episode_success_rate','residual_l2','pn_saturation','command_saturation'])
        vfile=(out/'validation.csv').open('w',newline='');vw=csv.writer(vfile)
        vw.writerow(['physical_steps','cases','successes','success_rate','selected_steps'])
        selection=[];best=dict(success=-1,steps=None)

        def save_bundle(directory,kind):
            directory.mkdir(parents=True,exist_ok=False)
            model.save(str(directory/'model.zip'));norm.save(str(directory/'vecnormalize.pkl'))
            write(directory/'manifest.json',dict(kind=kind,algorithm=args.algo,physical_steps=model.num_timesteps,expert_id=expert_id,
                seed=args.seed,weight_sha256=sha(directory/'model.zip'),normalizer_sha256=sha(directory/'vecnormalize.pkl'),
                config_sha256=sha(out/'config.json'),validation_case_manifest_sha256=case_hash,created_at_utc=stamp()))

        def validate(bundle):
            steps=model.num_timesteps;state('easy_validation',validation_steps=steps)
            result=evaluate(model,norm,val,cases);result.update(physical_steps=steps,case_manifest_sha256=case_hash)
            write(out/'validation'/f'validation_{steps}.json',result)
            selection.append(dict(physical_steps=steps,successes=result['successes'],cases=len(cases),bundle=str(bundle)))
            write(out/'selection_history.json',selection)
            if result['successes']>best['success']:
                best.update(success=result['successes'],steps=steps)
                selected=out/'selected';selected.mkdir(exist_ok=True)
                for name in ('model.zip','vecnormalize.pkl','manifest.json'):
                    tmp=selected/(name+'.tmp');shutil.copy2(bundle/name,tmp);tmp.replace(selected/name)
                meta=json.loads((selected/'manifest.json').read_text())
                meta.update(kind='validation_selected',successes=best['success'],cases=len(cases),source_bundle=str(bundle))
                write(selected/'manifest.json',meta)
            vw.writerow([steps,len(cases),result['successes'],result['success_rate'],best['steps']]);vfile.flush()
            print(json.dumps(dict(phase='easy_validation',expert_id=expert_id,algorithm=args.algo,seed=args.seed,
                physical_steps=steps,successes=result['successes'],selected_steps=best['steps'])),flush=True)
            return result

        class Logging(BaseCallback):
            def __init__(self):
                super().__init__();self.next_ckpt=checkpoint_interval;self.next_val=validation_interval;self.next_log=50000
                self.last_heartbeat=0.;self.success=[];self.diag=np.zeros(3);self.count=0
                self.reward_file=(out/'reward_components.jsonl').open('w')
            def _on_step(self):
                for info,done in zip(self.locals['infos'],self.locals['dones']):
                    self.diag+=[info['pn_residual_l2'],info['pn_saturated'],info['command_saturated']];self.count+=1
                    if done:
                        self.success.append(bool(info.get('done_goal',False)));self.success=self.success[-100:]
                        if 'reward_terms_episode' in info:
                            self.reward_file.write(json.dumps(dict(physical_steps=self.num_timesteps,
                                success=bool(info.get('done_goal',False)),components=info['reward_terms_episode']))+'\n')
                now=time.monotonic();sr=float(np.mean(self.success)) if self.success else None
                if now-self.last_heartbeat>=30:
                    state('training',steps_per_second=round(self.num_timesteps/max(.001,now-started),2),train_episode_success_rate=sr)
                    self.reward_file.flush();self.last_heartbeat=now
                if self.num_timesteps>=self.next_log:
                    eps=self.model.ep_info_buffer
                    writer.writerow([self.num_timesteps,round(now-started,2),round(self.num_timesteps/(now-started),2),
                        float(np.mean([e['r'] for e in eps])) if eps else None,float(np.mean([e['l'] for e in eps])) if eps else None,
                        sr,*(self.diag/max(1,self.count)).tolist()]);logfile.flush();self.diag[:]=0;self.count=0
                    while self.next_log<=self.num_timesteps:self.next_log+=50000
                if not args.benchmark and self.num_timesteps>=self.next_ckpt:
                    for p in model.policy.parameters():assert torch.isfinite(p).all(),'Nonfinite policy parameter'
                    bundle=out/'checkpoints'/f'step_{self.num_timesteps}';save_bundle(bundle,'periodic_checkpoint')
                    while self.next_ckpt<=self.num_timesteps:self.next_ckpt+=checkpoint_interval
                    if self.num_timesteps>=self.next_val:
                        validate(bundle)
                        while self.next_val<=self.num_timesteps:self.next_val+=validation_interval
                return True
            def _on_training_end(self):self.reward_file.close()

        state('training');model.learn(total_timesteps=budget,callback=Logging())
        if args.benchmark:
            write(out/'benchmark_result.json',dict(expert_id=expert_id,algorithm=args.algo,physical_steps=model.num_timesteps,
                wall_s=time.monotonic()-started,steps_per_second=model.num_timesteps/(time.monotonic()-started)))
            state('completed');return
        endpoint=out/'endpoint';save_bundle(endpoint,'budget_endpoint');result=validate(endpoint)
        write(out/'completed.json',dict(expert_id=expert_id,algorithm=args.algo,seed=args.seed,actual_physical_steps=model.num_timesteps,
            requested_physical_steps=budget,selected_steps=best['steps'],selected_successes=best['success'],
            endpoint_successes=result['successes'],validation_cases=len(cases),medium_hard_used=False,completed_at_utc=stamp()))
        state('completed',selected_steps=best['steps'],selected_successes=best['success'])
    except BaseException:
        state('failed',traceback=traceback.format_exc());raise
    finally:
        for f in (logfile,vfile):
            if f is not None:f.close()
        if norm is not None:norm.close()
        if val is not None:val.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--algo',choices=['SAC','TD3'],required=True)
    ap.add_argument('--domain',choices=['3d','aero'],required=True)
    ap.add_argument('--reward-id',choices=[f'R{i:02d}' for i in range(10)]+['O00','O01','P01','P02','P03','P04'],required=True)
    ap.add_argument('--structure',choices=['direct','pn_residual'],required=True)
    ap.add_argument('--workers',type=int,default=8);ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--budget',type=int,default=10_000_000);ap.add_argument('--validation-interval',type=int,default=1_000_000)
    ap.add_argument('--gradient-steps',type=int,default=2);ap.add_argument('--action-noise',type=float,default=0.1)
    ap.add_argument('--device',default='cpu');ap.add_argument('--output',required=True)
    ap.add_argument('--gamma',type=float,default=0.);ap.add_argument('--norm-reward',type=int,default=1)
    ap.add_argument('--reward-scale',type=float,default=1.0);ap.add_argument('--lr',type=float,default=3e-4)
    ap.add_argument('--learning-starts',type=int,default=10_000)
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--benchmark',action='store_true')
    run(ap.parse_args())
