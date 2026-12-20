"""PPO Easy expert trained on an LLM-written reward (Eureka-style); derived from train.py, physics/selection unchanged."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import argparse,copy,csv,hashlib,json,signal,shutil,time,traceback
from datetime import datetime,timezone
from functools import partial
from pathlib import Path
import numpy as np
import torch,gymnasium,stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv,VecNormalize,DummyVecEnv
from envs import validation_factory,CATALOG,PN_CONFIG,ExpertEnv
from stable_baselines3.common.monitor import Monitor
from llm_reward_env import LLMRewardEnv,load_fn
LLM_SRC=None;LLM_LOG=None
def factory(domain,reward_id,structure,seed,trace=False):
    return Monitor(LLMRewardEnv(ExpertEnv(domain,reward_id,structure,seed,False),LLM_SRC,LLM_LOG if trace else None))
from validate import evaluate,fingerprint

HERE=Path(__file__).resolve().parent
def stamp():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,obj):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def run(args):
    torch.set_num_threads(1)
    if args.device!='cpu':assert torch.cuda.is_available(),'Requested CUDA unavailable'
    baseline=json.loads((HERE/'source/original_config.json').read_text())[args.domain]
    config=copy.deepcopy(baseline['ppo']);config.pop('num_timesteps');config.pop('n_envs')
    assert args.workers>=1 and 32768%args.workers==0
    config['n_steps']=32768//args.workers
    budget=args.budget;checkpoint_interval=500000;validation_interval=args.validation_interval
    case_source=HERE/'reserved_validation_cases.json'
    if args.smoke:
        budget=512;checkpoint_interval=256;validation_interval=256
        config.update(n_steps=128//args.workers,batch_size=64,n_epochs=2)
        case_source=HERE/'development_cases.json'
    if args.benchmark:
        budget=8192;config['n_steps']=4096//args.workers
    cases=[c for c in json.loads(case_source.read_text()) if c['domain']==args.domain]
    if args.smoke:cases=cases[:2]
    assert len(cases)==(2 if args.smoke else 256) and all(c['band']=='easy' for c in cases)
    case_hash=hashlib.sha256(json.dumps(cases,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    expert_id=f'{args.domain}_LLM{args.tag}_{args.structure}'
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    global LLM_SRC,LLM_LOG
    LLM_SRC=Path(args.reward_code).read_text();load_fn(LLM_SRC);LLM_LOG=str(out/'episodes_w0.jsonl')
    shutil.copy2(args.reward_code,out/'reward_code.py')
    (out/'checkpoints').mkdir();(out/'validation').mkdir()
    started=time.monotonic();norm=None;val=None;model=None;logfile=None;vfile=None
    def state(phase,**extra):
        write(out/'state.json',dict(expert_id=expert_id,phase=phase,updated_at_utc=stamp(),pid=os.getpid(),
            requested_steps=budget,physical_steps=model.num_timesteps if model is not None else 0,
            workers=args.workers,device=args.device,wall_s=round(time.monotonic()-started,2),
            smoke_only=args.smoke,benchmark_only=args.benchmark,**extra))
    def interrupt(signum,frame):raise KeyboardInterrupt('Signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupt)
    state('initializing')
    try:
        weights=next(r['reward_weights'] for r in CATALOG['domains'][args.domain]['rewards'] if r['id']==args.reward_id)
        metadata=dict(expert_id=expert_id,domain=args.domain,reward_id=args.reward_id,action_structure=args.structure,
            algorithm='PPO',initialization='random',seed=args.seed,requested_physical_steps=budget,
            step_unit='sum of all physical environment transitions across workers',
            train_band='easy',validation_band='easy',validation_cases=len(cases),
            validation_case_manifest_sha256=case_hash,workers=args.workers,ppo=config,
            rollout_samples_per_update=args.workers*config['n_steps'],device=args.device,torch_threads=1,
            reward_weights=None,llm_reward_code_sha256=sha(args.reward_code),llm_reward_tag=args.tag,base_wrapper_reward_id=args.reward_id,pn=PN_CONFIG[args.domain] if args.structure=='pn_residual' else None,
            physics='unchanged original frozen 3d/aero environment; no axis80 modification',
            action_contract='complete normalized action supplied to original environment; external PN composition when selected',
            input_square_penalty='complete control, no extra residual penalty',
            normalizer=dict(norm_obs=True,norm_reward=True,clip_obs=10.,clip_reward=10.,gamma=.99,epsilon=1e-8),
            checkpoint_interval=checkpoint_interval,validation_interval=validation_interval,
            selection='highest independent Easy success count; earlier checkpoint breaks ties',
            medium_hard_used=False,smoke_only=args.smoke,benchmark_only=args.benchmark,
            runtime_versions=dict(torch=torch.__version__,gymnasium=gymnasium.__version__,
                stable_baselines3=stable_baselines3.__version__,numpy=np.__version__),
            budget_rounding='full PPO rollouts; endpoint at or above requested budget by less than one rollout',
            created_at_utc=stamp())
        write(out/'config.json',metadata);write(out/'validation_cases.json',cases)
        source_files=list(HERE.glob('*.py'))+list((HERE/'source').rglob('*.py'))+[
            HERE/'source/original_config.json',HERE/'protocol.json',HERE/'reward_candidates.json',case_source]
        write(out/'source_manifest.json',{p.relative_to(HERE).as_posix():sha(p) for p in sorted(source_files)})
        raw=SubprocVecEnv([partial(factory,args.domain,args.reward_id,args.structure,args.seed+1000*i,
            i==0) for i in range(args.workers)],start_method='fork')
        norm=VecNormalize(raw,**metadata['normalizer'])
        model=PPO('MlpPolicy',norm,seed=args.seed,device=args.device,verbose=0,**config)
        assert model.observation_space.shape==(28 if args.domain=='3d' else 38,)
        assert model.action_space.shape==(2,)
        if not args.benchmark:
            nval=min(4,len(cases))
            val=SubprocVecEnv([partial(validation_factory,args.domain,args.reward_id,args.structure,cases[i::nval])
                for i in range(nval)],start_method='fork')
        logfile=(out/'training.csv').open('w',newline='');writer=csv.writer(logfile)
        writer.writerow(['physical_steps','wall_s','steps_per_second','raw_episode_reward_mean','episode_length_mean',
            'train_episode_success_rate','residual_l2','pn_saturation','command_saturation'])
        vfile=(out/'validation.csv').open('w',newline='');vw=csv.writer(vfile)
        vw.writerow(['physical_steps','cases','successes','success_rate','selected_steps'])
        selection=[];initial_hashes={};best_success=-1;best_steps=None

        def save_bundle(directory,kind):
            directory.mkdir(parents=True,exist_ok=False)
            model.save(str(directory/'model.zip'));norm.save(str(directory/'vecnormalize.pkl'))
            manifest=dict(kind=kind,physical_steps=model.num_timesteps,expert_id=expert_id,
                weight_sha256=sha(directory/'model.zip'),normalizer_sha256=sha(directory/'vecnormalize.pkl'),
                config_sha256=sha(out/'config.json'),source_manifest_sha256=sha(out/'source_manifest.json'),
                validation_case_manifest_sha256=case_hash,created_at_utc=stamp())
            write(directory/'manifest.json',manifest)

        def validate(bundle):
            nonlocal best_success,best_steps
            steps=model.num_timesteps;state('easy_validation',validation_steps=steps)
            result=evaluate(model,norm,val,cases)
            for row in result['records']:
                if row['case_id'] in initial_hashes:assert initial_hashes[row['case_id']]==row['initial_hash']
                initial_hashes[row['case_id']]=row['initial_hash']
            result.update(physical_steps=steps,case_manifest_sha256=case_hash)
            write(out/'validation'/f'validation_{steps}.json',result)
            selection.append(dict(physical_steps=steps,successes=result['successes'],cases=len(cases),bundle=str(bundle)))
            write(out/'selection_history.json',selection);write(out/'validation_initial_hashes.json',initial_hashes)
            if result['successes']>best_success:
                best_success=result['successes'];best_steps=steps
                selected=out/'selected';selected.mkdir(exist_ok=True)
                for name in ('model.zip','vecnormalize.pkl','manifest.json'):
                    tmp=selected/(name+'.tmp');shutil.copy2(bundle/name,tmp);tmp.replace(selected/name)
                selected_meta=json.loads((selected/'manifest.json').read_text())
                selected_meta.update(kind='validation_selected',successes=best_success,cases=len(cases),source_bundle=str(bundle))
                write(selected/'manifest.json',selected_meta)
            vw.writerow([steps,len(cases),result['successes'],result['success_rate'],best_steps]);vfile.flush()
            print(json.dumps(dict(phase='easy_validation',expert_id=expert_id,physical_steps=steps,
                successes=result['successes'],cases=len(cases),selected_steps=best_steps)),flush=True)
            return result

        class Logging(BaseCallback):
            def __init__(self):
                super().__init__();self.next_ckpt=checkpoint_interval;self.next_val=validation_interval
                self.last_heartbeat=0.;self.success=[];self.diagnostics=np.zeros(3);self.count=0
                self.reward_file=(out/'reward_components.jsonl').open('w')
            def _on_step(self):
                for info,done in zip(self.locals['infos'],self.locals['dones']):
                    self.diagnostics += [info['pn_residual_l2'],info['pn_saturated'],info['command_saturated']];self.count+=1
                    if done:
                        self.success.append(bool(info.get('done_goal',False)));self.success=self.success[-100:]
                        if 'reward_terms_episode' in info:
                            self.reward_file.write(json.dumps(dict(physical_steps=self.num_timesteps,
                                success=bool(info.get('done_goal',False)),components=info['reward_terms_episode']))+'\n')
                now=time.monotonic()
                if now-self.last_heartbeat>=10:
                    state('training',steps_per_second=round(self.num_timesteps/max(.001,now-started),2),
                        train_episode_success_rate=float(np.mean(self.success)) if self.success else None)
                    self.reward_file.flush();self.last_heartbeat=now
                if not args.benchmark and self.num_timesteps>=self.next_ckpt:
                    bundle=out/'checkpoints'/f'step_{self.num_timesteps}';save_bundle(bundle,'periodic_checkpoint')
                    while self.next_ckpt<=self.num_timesteps:self.next_ckpt+=checkpoint_interval
                    if self.num_timesteps>=self.next_val:
                        validate(bundle)
                        while self.next_val<=self.num_timesteps:self.next_val+=validation_interval
                        state('training')
                return True
            def _on_rollout_end(self):
                elapsed=time.monotonic()-started;episodes=self.model.ep_info_buffer
                mr=float(np.mean([e['r'] for e in episodes])) if episodes else None
                ml=float(np.mean([e['l'] for e in episodes])) if episodes else None
                for p in model.policy.parameters():assert torch.isfinite(p).all(),'Nonfinite policy parameter'
                sr=float(np.mean(self.success)) if self.success else None
                values=[self.num_timesteps,round(elapsed,2),round(self.num_timesteps/elapsed,2),mr,ml,sr,
                    *(self.diagnostics/max(1,self.count)).tolist()]
                writer.writerow(values);logfile.flush();self.reward_file.flush()
                state('training',steps_per_second=values[2],mean_raw_episode_reward=mr,train_episode_success_rate=sr)
                print(json.dumps(dict(phase='training',expert_id=expert_id,physical_steps=self.num_timesteps,
                    wall_s=values[1],steps_per_second=values[2],train_episode_success_rate=sr)),flush=True)
                self.diagnostics[:]=0;self.count=0
            def _on_training_end(self):self.reward_file.close()

        state('training');model.learn(total_timesteps=budget,callback=Logging())
        if args.benchmark:
            result=dict(expert_id=expert_id,device=args.device,workers=args.workers,
                physical_steps=model.num_timesteps,wall_s=time.monotonic()-started,
                steps_per_second=model.num_timesteps/(time.monotonic()-started),benchmark_only=True)
            write(out/'benchmark_result.json',result);state('completed',steps_per_second=result['steps_per_second']);return
        endpoint=out/'endpoint';save_bundle(endpoint,'budget_endpoint');result=validate(endpoint)
        if args.smoke:
            dummy=DummyVecEnv([partial(factory,args.domain,args.reward_id,args.structure,9981,False)])
            loaded=VecNormalize.load(str(endpoint/'vecnormalize.pkl'),dummy);loaded.training=False;loaded.norm_reward=False
            restored=PPO.load(str(endpoint/'model.zip'),device=args.device)
            try:
                again=evaluate(restored,loaded,val,cases)
                assert result['records']==again['records'],'Reload changed validation'
                write(out/'reload_check.json',dict(status='PASS',complete_records_identical=True,formal_model=False))
            finally:loaded.close()
        completed=dict(expert_id=expert_id,actual_physical_steps=model.num_timesteps,requested_physical_steps=budget,
            selected_steps=best_steps,selected_successes=best_success,endpoint_successes=result['successes'],
            validation_cases=len(cases),smoke_only=args.smoke,medium_hard_used=False,completed_at_utc=stamp())
        write(out/'completed.json',completed);state('completed',selected_steps=best_steps,selected_successes=best_success)
    except BaseException:
        state('failed',traceback=traceback.format_exc());raise
    finally:
        if logfile is not None:logfile.close()
        if vfile is not None:vfile.close()
        if norm is not None:norm.close()
        if val is not None:val.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--domain',choices=['3d','aero'],required=True)
    ap.add_argument('--reward-id',choices=[f'R{i:02d}' for i in range(10)],required=True)
    ap.add_argument('--structure',choices=['direct','pn_residual'],required=True)
    ap.add_argument('--workers',type=int,default=8);ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--device',default='cpu');ap.add_argument('--output',required=True)
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--benchmark',action='store_true')
    ap.add_argument('--reward-code',required=True);ap.add_argument('--tag',required=True)
    ap.add_argument('--budget',type=int,default=50000000);ap.add_argument('--validation-interval',type=int,default=5000000)
    run(ap.parse_args())
