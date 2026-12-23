"""Medium-only training of a two-expert high-level controller, Medium dev selection, Hard test.

  check : forced single-expert runs through the gate env must reproduce the stored Hard vectors.
  train : PPO (discrete / soft_moe / duration) or DQN gate on the Medium band;
          checkpoint + Medium dev every `dev_every` physical steps; selected = best Medium dev success,
          then mean raw return, then earlier checkpoint (no Hard use); then Hard 1000 test.
  test  : selected gate + both fixed experts on Hard 1000.
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(k, '1')
import argparse, collections, hashlib, json, time
from functools import partial
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
import gate_env as G
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(path, obj):
    path = Path(path); tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1)); tmp.replace(path)


def summary(res): return {k: v for k, v in res.items() if k != 'rows'}


def vector(res): return ''.join(str(r['success']) for r in sorted(res['rows'], key=lambda r: r['case_id']))


class Track(BaseCallback):
    def __init__(self, box):
        super().__init__(); self.box = box

    def _on_step(self):
        for info in self.locals['infos']:
            self.box['ticks'] += info.get('ticks', 0); self.box['decisions'] += 1
            ep = info.get('gate_episode')
            if ep: self.box['outcomes'][ep['flag']] += 1; self.box['episodes'] += 1
        return True


def cmd_check(a):
    cfg = json.loads(Path(a.config).read_text()); vec = json.loads(Path(a.vectors).read_text())
    cases = G.hard_cases(cfg['domain'])[:a.limit]; out = {}
    for k, key in enumerate(['outcome_only', 'process']):
        res = G.evaluate(cfg, f'fixed:{k}', cases, a.workers); got = vector(res); want = vec[key][:len(cases)]
        flips = sum(x != y for x, y in zip(got, want))
        out[key] = dict(success=res['success'], cases=len(cases), stored=want.count('1'), flips=flips)
        print(key, out[key], flush=True)
    write(Path(a.out), out)


def build_model(cfg, norm, box):
    net = list(cfg['net'])
    if cfg.get('learner', 'ppo') == 'dqn':
        model = DQN('MlpPolicy', norm, seed=cfg['seed'], device='cpu', learning_rate=cfg['learning_rate'],
                    buffer_size=cfg['buffer_size'], learning_starts=cfg['learning_starts'], batch_size=cfg['batch_size'],
                    train_freq=cfg['train_freq'], gradient_steps=cfg['gradient_steps'], gamma=cfg['gamma'],
                    target_update_interval=cfg['target_update_interval'], exploration_final_eps=cfg['exploration_final_eps'],
                    policy_kwargs=dict(net_arch=net))
        # epsilon follows actual physical steps, not SB3's per-learn-call nominal progress
        frac, lo, budget = cfg['exploration_fraction'], cfg['exploration_final_eps'], cfg['budget']
        model.exploration_schedule = lambda _: max(lo, 1. - (1. - lo) * min(1., box['ticks'] / (frac * budget)))
        return model
    return PPO('MlpPolicy', norm, seed=cfg['seed'], device='cpu', learning_rate=cfg['learning_rate'], n_steps=cfg['rollout_steps'],
               batch_size=cfg['batch_size'], n_epochs=cfg['n_epochs'], gamma=cfg['gamma'], gae_lambda=cfg['gae_lambda'],
               ent_coef=cfg['ent_coef'], policy_kwargs=dict(net_arch=dict(pi=net, vf=net)))


def bc_init(model, norm, cfg, out):
    """BC+PPO: copy the matching offline BC actor (Tanh 256x256) and its input normalizer; the critic stays fresh."""
    d = Path(cfg['bc_dir']); data = torch.load(d / 'bc.pt', map_location='cpu', weights_only=False)
    dim = model.observation_space.shape[0]; assert data['dim'] == dim and data['seed'] == cfg['seed'] and data['domain'] == cfg['domain']
    bc = torch.nn.Sequential(torch.nn.Linear(dim, 256), torch.nn.Tanh(), torch.nn.Linear(256, 256), torch.nn.Tanh(), torch.nn.Linear(256, 2))
    bc.load_state_dict(data['model']); bc.eval()
    model.policy.mlp_extractor.policy_net.load_state_dict({k: v for k, v in bc.state_dict().items() if k.startswith(('0.', '2.'))})
    model.policy.action_net.load_state_dict(bc[4].state_dict())
    mean, std = np.asarray(data['mean'], np.float64), np.asarray(data['std'], np.float64)
    norm.epsilon = 1e-16; norm.obs_rms.mean = mean.copy(); norm.obs_rms.var = np.maximum(std ** 2 - norm.epsilon, 1e-20)
    norm.obs_rms.count = float(data['train_samples'])
    probe = np.stack((mean, mean + std, mean - std)).astype(np.float32)
    with torch.no_grad():
        lhs = bc(torch.as_tensor(np.clip((probe - mean) / std, -10., 10.), dtype=torch.float32))
        rhs = model.policy.action_net(model.policy.mlp_extractor.policy_net(torch.as_tensor(norm.normalize_obs(probe), dtype=torch.float32)))
    err = float((lhs - rhs).abs().max()); assert err < 1e-4, err
    write(out / 'bc_init.json', dict(bc=str(d / 'bc.pt'), bc_sha256=sha(d / 'bc.pt'), selected_epoch=data['selected_epoch'],
                                     val_acc=data['val_acc'], logit_max_abs_error=err, critic='fresh', normalizer_count=norm.obs_rms.count))


def cmd_train(a):
    cfg = json.loads(Path(a.config).read_text())
    out = Path(cfg['output']); out.mkdir(parents=True, exist_ok=a.resume_ok); (out / 'checkpoints').mkdir(exist_ok=True)
    (out / 'development').mkdir(exist_ok=True)
    cfg['expert_model_sha256'] = [sha(Path(p) / 'model.zip') for p in cfg['experts']]
    cfg['code_sha256'] = {n: sha(Path(G.__file__).parent / n) for n in ('gate_env.py', 'gate.py', 'opponents.py', 'noise.py')}
    write(out / 'config.json', cfg)
    dev_cases = G.medium_dev_cases(cfg['domain'], cfg['development_cases'])
    begin = time.monotonic(); box = dict(ticks=0, decisions=0, episodes=0, outcomes=collections.Counter())
    history = []; best = None

    def state(phase, **extra):
        write(out / 'state.json', dict(phase=phase, task_steps=box['ticks'], decisions=box['decisions'], episodes=box['episodes'],
                                       outcomes=dict(box['outcomes']), budget=cfg['budget'], wall_s=round(time.monotonic() - begin, 1),
                                       development=history, best=best, **extra))

    state('baselines')
    base = {}
    for k in range(len(cfg['experts'])):
        res = G.evaluate(cfg, f'fixed:{k}', dev_cases, cfg['eval_workers']); base[cfg['names'][k]] = res
    union = sum(any(r['success'] for r in rows) for rows in zip(*[sorted(v['rows'], key=lambda r: r['case_id']) for v in base.values()]))
    write(out / 'medium_dev_baselines.json', dict(cases=len(dev_cases), oracle=union, **{k: summary(v) for k, v in base.items()},
                                                 vectors={k: vector(v) for k, v in base.items()}))
    raw = SubprocVecEnv([partial(G.make_train_env, cfg, i) for i in range(cfg['workers'])], start_method='forkserver')
    dqn = cfg.get('learner', 'ppo') == 'dqn'
    norm = VecNormalize(raw, norm_obs=True, norm_reward=not dqn, gamma=cfg['gamma'], clip_obs=10.)
    model = build_model(cfg, norm, box)
    if cfg.get('init') == 'bc': bc_init(model, norm, cfg, out)

    def save(tag):
        d = out / 'checkpoints' / tag; d.mkdir(exist_ok=True)
        model.save(str(d / 'model.zip')); norm.save(str(d / 'vecnormalize.pkl')); return d

    def develop(d):
        nonlocal best
        state('development', checkpoint=str(d))
        res = G.evaluate(cfg, d, dev_cases, cfg['eval_workers']); write(out / 'development' / f'{d.name}.json', res)
        row = dict(checkpoint=d.name, task_steps=box['ticks'], **{k: v for k, v in summary(res).items() if k != 'chooser'})
        history.append(row); score = (res['success'], res['mean_raw_return'])
        if best is None or score > tuple(best['score']):  # strict: earlier checkpoint wins ties
            best = dict(checkpoint=str(d), task_steps=box['ticks'], score=list(score),
                        selection='Medium dev success, then mean raw return, then earlier checkpoint; no Hard use')
            write(out / 'selected_checkpoint.json', best)
        print(json.dumps(row), flush=True)

    develop(save('task_0')); nxt = cfg['dev_every']; state('training')
    chunk = cfg['workers'] * cfg['rollout_steps']
    while box['ticks'] < cfg['budget']:
        model.learn(chunk, reset_num_timesteps=False, callback=Track(box))
        state('training')
        if box['ticks'] >= nxt or box['ticks'] >= cfg['budget']:
            develop(save(f"task_{box['ticks']}")); nxt += cfg['dev_every']
    norm.close()
    state('testing')
    cmd_test_cfg(cfg, out, cfg['eval_workers'])
    state('done')


def cmd_test_cfg(cfg, out, workers):
    best = json.loads((out / 'selected_checkpoint.json').read_text())
    cases = G.hard_cases(cfg['domain'])[:cfg.get('test_cases', 1000)]; res = {}  # test_cases < 1000 only in smoke configs
    res['gate'] = G.evaluate(cfg, best['checkpoint'], cases, workers)
    for k, n in enumerate(cfg['names']): res[n] = G.evaluate(cfg, f'fixed:{k}', cases, workers)
    vec = {k: vector(v) for k, v in res.items()}
    o, p = vec[cfg['names'][0]], vec[cfg['names'][1]]
    oracle = sum(x == '1' or y == '1' for x, y in zip(o, p))
    rep = dict(selected=best, hard_cases=len(cases), oracle=oracle,
               **{k: summary(v) for k, v in res.items()}, vectors=vec)
    if cfg.get('stored_vectors'):
        st = json.loads(Path(cfg['stored_vectors']).read_text())
        rep['reproduction_flips'] = {n: sum(x != y for x, y in zip(vec[n], st[key])) for n, key in zip(cfg['names'], ['outcome_only', 'process'])}
    write(out / 'hard_test.json', rep); write(out / 'hard_test_rows.json', {k: v['rows'] for k, v in res.items()})
    print(json.dumps({k: v for k, v in rep.items() if k != 'vectors'}), flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check'); c.add_argument('--config', required=True); c.add_argument('--vectors', required=True)
    c.add_argument('--limit', type=int, default=1000); c.add_argument('--workers', type=int, default=16); c.add_argument('--out', required=True)
    t = sub.add_parser('train'); t.add_argument('--config', required=True); t.add_argument('--resume-ok', action='store_true')
    s = sub.add_parser('test'); s.add_argument('--config', required=True); s.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    if a.cmd == 'check': cmd_check(a)
    elif a.cmd == 'train': cmd_train(a)
    else:
        cfg = json.loads(Path(a.config).read_text()); cmd_test_cfg(cfg, Path(cfg['output']), a.workers)


if __name__ == '__main__':
    main()
