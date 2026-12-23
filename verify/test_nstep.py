import sys,numpy as np,torch,gymnasium as gym
sys.path.insert(0,sys.argv[1])
from train_offpolicy_fix import NStepReplayBuffer
from stable_baselines3.common.buffers import ReplayBuffer
osp=gym.spaces.Box(-np.inf,np.inf,(3,),np.float32);asp=gym.spaces.Box(-1,1,(2,),np.float32)
def fill(buf,T,seed):
    rng=np.random.default_rng(seed)
    for t in range(T):
        o=rng.normal(size=(3,3));no=rng.normal(size=(3,3));a=rng.uniform(-1,1,(3,2));r=rng.normal(size=3)
        d=rng.random(3)<0.15;to=d&(rng.random(3)<0.4)
        buf.add(o,no,a,r,d,[{'TimeLimit.truncated':bool(x)} for x in to])
bad=0
for T in (37,123):
    pass
for T in (37,123):
    for n,g in ((1,.9),(5,.9),(10,.999)):
        buf=NStepReplayBuffer(150,osp,asp,'cpu',n_envs=3,n_step=n,gamma=g);fill(buf,T,T)
        for trial in range(20):
            np.random.seed(trial);s=buf.sample(64)
            np.random.seed(trial);inds=np.random.randint(0,buf.buffer_size if buf.full else buf.pos,size=64)
            env=np.random.randint(0,3,size=64)
            for b in range(64):
                i,e=inds[b],env[b];R=0.;gg=1.;k=0;cur=i
                while True:
                    R+=gg*buf.rewards[cur,e];gg*=g;k+=1;last=cur
                    if buf.dones[cur,e] or k==n:break
                    nxt=(cur+1)%buf.buffer_size
                    if nxt==buf.pos:break
                    cur=nxt
                mask=1-buf.dones[last,e]*(1-buf.timeouts[last,e])
                ok=(abs(s.rewards[b,0].item()-R)<1e-5 and abs((1-s.dones[b,0].item())*g-mask*gg)<1e-5
                    and np.allclose(s.next_observations[b].numpy(),buf.next_observations[last,e]) and np.allclose(s.observations[b].numpy(),buf.observations[i,e]))
                bad+=not ok
        if n==1:
            ref=ReplayBuffer(150,osp,asp,'cpu',n_envs=3);fill(ref,T,T)
            for trial in range(5):
                np.random.seed(trial);a=buf.sample(64);np.random.seed(trial);b2=ref.sample(64)
                bad+=not all(torch.allclose(x,y) for x,y in zip(a,b2))
print('mismatches',bad)
# absorbing modes
for mode,expect in (('none',[1,1,0,0]),('oob',[1,0,0,0]),('all',[0,0,0,0])):
    b=NStepReplayBuffer(40,osp,asp,'cpu',n_envs=4,n_step=3,gamma=.9,absorbing=mode)
    for t in range(15):
        infos=[{'TimeLimit.truncated':True,'done_timeout':True},{'TimeLimit.truncated':True,'done_oob':True},{'done_caught':True},{}]
        b.add(np.zeros((4,3)),np.zeros((4,3)),np.zeros((4,2)),np.zeros(4),np.array([1,1,1,0]),infos)
    ok=all((b.timeouts[i]==np.array(expect)).all() for i in range(b.buffer_size))
    print('absorbing',mode,'ok' if ok else 'BAD',b.timeouts[0])
