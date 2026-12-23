"""Load-aware CPU job queue for one host (rcqueue + job dependencies).

job["needs"]: optional list of files that must all exist before the job may start.

jobs.json : [{"id","cost","cmd":[...],"cwd","out","done":{"file":path,"key":optional,"value":optional}}]
host.json : {"budget": cores we may occupy, "max_total_frac": 0.92, "min_free_gib": 5, "python": [...]}
Touch STOP to stop launching new jobs (running jobs continue).
Never touches processes it did not start.
"""
import fcntl,json,os,shutil,subprocess,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
Q=Path(__file__).resolve().parent
def now():return datetime.now(timezone.utc).isoformat()
def atomic(p,v):
    p=Path(p);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=1)+'\n');t.replace(p)
def done(job):
    d=job['done'];p=Path(d['file'])
    if not p.exists():return False
    if 'key' not in d:return True
    try:return json.loads(p.read_text()).get(d['key'])==d['value']
    except Exception:return False
def alive(pid,start):
    try:
        st=Path(f'/proc/{pid}/stat').read_text().split()
        return st[2]!='Z' and int(st[21])==start
    except Exception:return False
def starttime(pid):return int(Path(f'/proc/{pid}/stat').read_text().split()[21])

def main():
    lock=(Q/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    host=json.loads((Q/'host.json').read_text());jobs=json.loads((Q/'jobs.json').read_text())
    py=host['python'];ncpu=os.cpu_count();logs=Q/'logs';logs.mkdir(exist_ok=True)
    statef=Q/'status.json';old=json.loads(statef.read_text()) if statef.exists() else {}
    running={k:v for k,v in old.get('running',{}).items() if alive(v['pid'],v['start'])}
    attempts=old.get('attempts',{});failed=set(old.get('failed',[]))
    last_launch=0.
    while True:
        jobs=json.loads((Q/'jobs.json').read_text());byid={j['id']:j for j in jobs}
        for jid,r in list(running.items()):
            if not alive(r['pid'],r['start']):
                del running[jid]
                if jid in byid and not done(byid[jid]) and attempts.get(jid,0)>=2:failed.add(jid)
        completed=[j['id'] for j in jobs if done(j)]
        pending=[j for j in jobs if j['id'] not in running and j['id'] not in completed and j['id'] not in failed]
        ready=[j for j in pending if all(Path(f).exists() for f in j.get('needs',[]))]
        used=sum(byid[j]['cost'] for j in running if j in byid)
        load1=os.getloadavg()[0];others=max(0.,load1-used)
        v=os.statvfs(str(Q));free=v.f_bavail*v.f_frsize/1024**3
        stop=(Q/'STOP').exists()
        if pending and not stop and free>host.get('min_free_gib',5) and time.time()-last_launch>45:
            fits=[x for x in ready if used+x['cost']<=host['budget'] and others+used+x['cost']<=ncpu*host.get('max_total_frac',.92)]
            j=fits[0] if fits else None
            if j is not None:
                out=Path(j['out'])
                if out.exists():
                    out.rename(out.with_name(out.name+f'.stale_{int(time.time())}'))
                out.parent.mkdir(parents=True,exist_ok=True)
                attempts[j['id']]=attempts.get(j['id'],0)+1
                cmd=[py if c=='{PY}' else c for c in j['cmd']]
                cmd=[x for c in cmd for x in (c if isinstance(c,list) else [c])]
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
                         CUDA_VISIBLE_DEVICES='',PYTHONNOUSERSITE='1',**host.get('env',{}))
                with (logs/f"{j['id']}.a{attempts[j['id']]}.log").open('w') as lf:
                    p=subprocess.Popen(cmd,cwd=j['cwd'],env=env,stdin=subprocess.DEVNULL,stdout=lf,stderr=subprocess.STDOUT,start_new_session=True)
                running[j['id']]=dict(pid=p.pid,start=starttime(p.pid),launched=now(),attempt=attempts[j['id']])
                last_launch=time.time()
        atomic(statef,dict(updated=now(),host=host.get('name'),ncpu=ncpu,load1=load1,others_load=round(others,1),used_cost=used,
            budget=host['budget'],free_gib=round(free,1),stop=stop,total=len(jobs),completed=len(completed),
            running=running,pending=[j['id'] for j in pending],ready=len(ready),failed=sorted(failed),attempts=attempts))
        if not pending and not running:break
        time.sleep(15)
    atomic(statef,dict(json.loads(statef.read_text()),finished=now()))

if __name__=='__main__':
    try:main()
    except BlockingIOError:print('queue already running');sys.exit(0)
    except BaseException:
        (Q/'queue_crash.txt').write_text(traceback.format_exc());raise
