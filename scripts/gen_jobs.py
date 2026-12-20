"""Generate per-host job lists for phase 1 (expert training).

Usage: python gen_jobs.py <hosts.json> [out_dir]
hosts.json: {name: {root, budget (cores), small (bool, small disk -> no PPO),
                    python: [interpreter], env: {extra environment}}}; see hosts.example.json.
"""
import json,sys
from pathlib import Path
if len(sys.argv)<2:sys.exit(__doc__)
HOSTS=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
OUT=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parent/'deploy';OUT.mkdir(parents=True,exist_ok=True)
for h in HOSTS.values():h.setdefault('env',{});h.setdefault('small',False)
EXPERTS=[(d,f'R{i:02d}',s) for d in ('3d','aero') for i in range(10) for s in ('direct','pn_residual')]
RERUN_S0={('3d','R02','pn_residual'),('3d','R08','direct'),('aero','R02','pn_residual'),('3d','R06','pn_residual')}
HOURS={'PPO':9.,'SAC':11.,'TD3':7.};COST={'PPO':8,'SAC':2,'TD3':2}
specs=[]
def add(algo,d,r,s,seed,tier):specs.append(dict(algo=algo,domain=d,reward=r,structure=s,seed=seed,tier=tier))
for e in sorted(RERUN_S0):add('PPO',*e,0,0)
for e in EXPERTS:add('PPO',*e,1,1)
for e in EXPERTS:add('SAC',*e,0,2);add('TD3',*e,0,2)
for e in EXPERTS:add('PPO',*e,2,3)
for seed,tier in ((1,4),(2,5)):
    for e in EXPERTS:add('SAC',*e,seed,tier);add('TD3',*e,seed,tier)
# Greedy core-hour balancing; PPO avoided on small-disk hosts.
load={h:0. for h in HOSTS};assign={h:[] for h in HOSTS}
for sp in sorted(specs,key=lambda x:(x['tier'],-HOURS[x['algo']])):
    ok=[h for h in HOSTS if not (sp['algo']=='PPO' and HOSTS[h]['small'])]
    h=min(ok,key=lambda h:(load[h]+HOURS[sp['algo']]*COST[sp['algo']])/HOSTS[h]['budget'])
    load[h]+=HOURS[sp['algo']]*COST[sp['algo']];assign[h].append(sp)
summary={}
for h,cfg in HOSTS.items():
    r=cfg['root'];jobs=[]
    for sp in sorted(assign[h],key=lambda x:x['tier']):
        eid=f"{sp['domain']}_{sp['reward']}_{sp['structure']}";jid=f"{sp['algo']}_{eid}_s{sp['seed']}"
        out=f"{r}/runs/{sp['algo']}/{eid}_s{sp['seed']}"
        if sp['algo']=='PPO':cmd=['{PY}','-u','train.py']
        else:cmd=['{PY}','-u','train_offpolicy.py','--algo',sp['algo'],'--budget','10000000','--gradient-steps','2']
        cmd+=['--domain',sp['domain'],'--reward-id',sp['reward'],'--structure',sp['structure'],'--workers','8','--seed',str(sp['seed']),'--output',out]
        jobs.append(dict(id=jid,cost=COST[sp['algo']],cmd=cmd,cwd=f'{r}/code',out=out,done=dict(file=f'{out}/completed.json'),
            algo=sp['algo'],tier=sp['tier']))
    d=OUT/h;d.mkdir(exist_ok=True)
    (d/'jobs.json').write_text(json.dumps(jobs,indent=1))
    (d/'host.json').write_text(json.dumps(dict(name=h,root=r,budget=cfg['budget'],max_total_frac=.92,min_free_gib=4,python=cfg['python'],env=cfg['env']),indent=1))
    summary[h]=dict(jobs=len(jobs),PPO=sum(j['algo']=='PPO' for j in jobs),SAC=sum(j['algo']=='SAC' for j in jobs),TD3=sum(j['algo']=='TD3' for j in jobs),
        est_hours=round(load[h]/cfg['budget'],1))
(OUT/'summary.json').write_text(json.dumps(dict(total=len(specs),hosts=summary),indent=1,ensure_ascii=False))
print(json.dumps(summary,indent=1),len(specs))
