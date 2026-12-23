"""Write configs + queue jobs for the full SDRL suite (PPO / SAC / TD3 bottoms).  usage: python make_jobs.py <suite_root>

Bottom pair per (algo, domain): the most complementary O01 + P04 pn_residual pair
(same structure and seed, oracle > 50%, largest gain over the stronger expert).
Gate protocol (all trained methods): Medium-only training, 20M physical steps, Medium dev (256) every 1M,
selection by dev success, Hard 1000 test.  Main SDRL = full meta-state input (paper figure).
Queue order = priority: main gates -> main/fixed evaluations -> ablations -> trained baselines -> their evaluations.
"""
import json, sys
from pathlib import Path

S = Path(sys.argv[1]); C = S / 'code'
RT = S.parent / 'rt'  # sklearn 1.7.2 / scipy live in a separate target dir, appended last (only offline jobs need them)
SKENV = ['env', f'PYTHONPATH={C}:{RT}/reward_pool_runtime_20261109/lib/python3.10/site-packages:{RT}/sklearn172_target']
PAIRS = {  # (algo, domain): (expert dir names under experts/<algo>/, hard-vector file)
    ('ppo', '3d'): ('PPO', '3d_O01_pn_residual_s0', '3d_P04_pn_residual_s0'),
    ('ppo', 'aero'): ('PPO', 'aero_O01_pn_residual_s2', 'aero_P04_pn_residual_s2'),
    ('td3', '3d'): ('TD3', 'TD3_AHR_3d_O01_pn_residual_s0', 'TD3_AHR_3d_P04_pn_residual_s0'),
    ('td3', 'aero'): ('TD3', 'TD3_AHR_aero_O01_pn_residual_s0', 'TD3_AHR_aero_P04_pn_residual_s0'),
    ('sac', '3d'): ('SAC', 'SAC_AHZ_3d_O01_pn_residual_s0', 'SAC_AHZ_3d_P04_pn_residual_s0'),
    ('sac', 'aero'): ('SAC', 'SAC_AHZ_aero_O01_pn_residual_s0', 'SAC_AHZ_aero_P04_pn_residual_s0'),
}
META = ['obs', 'actions', 'values', 'memory', 'switch_rate']
BASE = dict(train_band='medium', period=5, reward='success', budget=20_000_000, dev_every=1_000_000,
            development_cases=256, workers=16, eval_workers=16, rollout_steps=256, batch_size=512, n_epochs=10,
            learning_rate=3e-4, gamma=.999, ent_coef=.01, net=[256, 256], method='discrete', learner='ppo',
            inputs=META, train_noise='N0', train_opponent='O0',
            protocol='Medium-only gate over frozen Easy-trained experts; Medium dev selection; Hard 1000 test')
LAM = {'3d': .99, 'aero': .95}


def variant(v, dom):
    lam = LAM[dom]
    if v == 'meta': return {}
    if v == 'value': return dict(inputs=['obs', 'actions', 'values'])
    if v == 'novalue': return dict(inputs=['obs', 'actions'])
    if v == 'state': return dict(inputs=['obs'])
    if v in ('h1', 'h10'):
        h = 1 if v == 'h1' else 10
        return dict(period=h, gamma=.999 ** (h / 5), gae_lambda=lam ** (h / 5), rollout_steps=1280 // h)
    if v == 'wide512': return dict(net=[512, 512])
    if v == 'noisy': return dict(train_noise='N1')
    if v == 'longgae': return dict(gae_lambda={'3d': .999, 'aero': .99}[dom])
    if v == 'rhybrid': return dict(reward='hybrid')
    if v == 'rneutral': return dict(reward='neutral')
    if v == 'softmoe': return dict(method='soft_moe')
    if v == 'duration': return dict(method='duration')
    if v == 'dqn': return dict(learner='dqn', learning_rate=1e-4, buffer_size=100_000, learning_starts=1000, batch_size=256,
                               train_freq=4, gradient_steps=1, target_update_interval=1000,  # original: collect 4 decisions, 1 gradient step
                               exploration_fraction=.2, exploration_final_eps=.05)
    if v == 'bcppo': return dict(init='bc')  # bc_dir filled in cfg_for
    raise KeyError(v)


MAIN = ['meta', 'value', 'novalue']
ABL = ['state', 'h1', 'h10', 'wide512', 'noisy', 'longgae', 'rhybrid', 'rneutral']
BASEL = ['softmoe', 'duration', 'dqn']
OFFLINE = ['bc', 'tree', 'mc1', 'mcvote', 'mcboot']  # fitted by offline.py around the main gate of the same seed
SEEDS = [0, 1, 2]


def cfg_for(algo, dom, v, seed, smoke=False):
    A, o, p = PAIRS[(algo, dom)]
    name = f'{algo}_{dom}_{v}_s{seed}' + ('_smoke' if smoke else '')
    cfg = dict(BASE, name=name, algo=algo, domain=dom, variant=v, seed=seed, gae_lambda=LAM[dom],
               names=['O01', 'P04'], expert_algos=[A, A],
               experts=[str(S / 'experts' / A / e / 'selected') for e in (o, p)],
               stored_vectors=str(S / 'hard_vectors' / f'{algo}_{dom}.json'), output=str(S / 'runs' / name))
    cfg.update(variant(v, dom)); cfg['use_value'] = 'values' in cfg['inputs']
    if v == 'bcppo': cfg['bc_dir'] = str(S / 'offline' / f'{algo}_{dom}_meta_s{seed}')
    if smoke:
        cfg.update(budget=20_000, dev_every=10_000, development_cases=8, workers=4, eval_workers=4,
                   rollout_steps=max(16, cfg['rollout_steps'] // 4), batch_size=128, n_epochs=2, smoke=True, test_cases=16)
        if cfg['learner'] == 'dqn': cfg.update(learning_starts=200, buffer_size=5000)
    return cfg


def main():
    (S / 'configs').mkdir(exist_ok=True)
    jobs = []
    def train_job(cfg):
        out = cfg['output']
        jobs.append(dict(id='T_' + cfg['name'], cost=16, cwd=str(C), out=out, done=dict(file=out + '/hard_test.json'),
                         cmd=['{PY}', '-u', 'gate.py', 'train', '--config', str(S / 'configs' / (cfg['name'] + '.json'))]))
    def eval_job(cfg, chooser, suite, tag=None, needs_train=True, needs=None, sk=False):
        tag = tag or chooser.replace(':', '').replace('.', '')
        out = str(S / 'evals' / cfg['name'] / f'{suite}_{tag}.json')
        j = dict(id=f'E_{cfg["name"]}_{suite}_{tag}', cost=16, cwd=str(C), out=out + '.run', done=dict(file=out),
                 cmd=(SKENV if sk else []) + ['{PY}', '-u', 'eval_suite.py', '--config', str(S / 'configs' / (cfg['name'] + '.json')),
                      '--chooser', chooser, '--suite', suite, '--workers', '16', '--out', out])
        if needs_train: j['needs'] = [cfg['output'] + '/hard_test.json']
        if needs: j['needs'] = j.get('needs', []) + needs
        jobs.append(j)
    def offline_job(cfg):
        out = str(S / 'offline' / cfg['name'])
        jobs.append(dict(id='O_' + cfg['name'], cost=16, cwd=str(C), out=out, done=dict(file=out + '/fit.json'),
                         needs=[cfg['output'] + '/hard_test.json'],
                         cmd=SKENV + ['{PY}', '-u', 'offline.py', 'build', '--config', str(S / 'configs' / (cfg['name'] + '.json')),
                                      '--out', out, '--workers', '16']))
        return out
    cfgs = {}
    for (algo, dom) in PAIRS:
        for v in MAIN + ABL + BASEL + ['bcppo']:
            for s in SEEDS:
                c = cfg_for(algo, dom, v, s); cfgs[c['name']] = c
                (S / 'configs' / (c['name'] + '.json')).write_text(json.dumps(c, indent=1))
        for v in ('meta', 'softmoe', 'duration', 'dqn', 'h1'):
            c = cfg_for(algo, dom, v, 0, smoke=True)
            (S / 'configs' / (c['name'] + '.json')).write_text(json.dumps(c, indent=1))
    pd = list(PAIRS)
    def main_evals(s):
        for (algo, dom) in pd:
            c = cfgs[f'{algo}_{dom}_meta_s{s}']
            for suite in ('hold', 'c16', 'noise', 'opponents'): eval_job(c, 'selected', suite, tag='gate')
    # 1 seed-0 main SDRL gates (3 inputs), then everything needed for a complete seed-0 table
    for (algo, dom) in pd:
        for v in MAIN: train_job(cfgs[f'{algo}_{dom}_{v}_s0'])
    # 2 fixed controllers (no training) + seed-0 main gate evaluations
    for (algo, dom) in pd:
        ref = cfgs[f'{algo}_{dom}_meta_s0']
        for ch in ('fixed:0', 'fixed:1', 'pn', 'blend:0.5'):
            for suite in ('c16', 'noise', 'opponents'): eval_job(ref, ch, suite, needs_train=False)
    main_evals(0)
    # 2b seeds 1, 2 of the main gates and their evaluations
    for s in SEEDS[1:]:
        for (algo, dom) in pd:
            for v in MAIN: train_job(cfgs[f'{algo}_{dom}_{v}_s{s}'])
    for s in SEEDS[1:]: main_evals(s)
    # 2c offline baselines: teacher = main gate of the same seed; BC / teacher tree / 3 MC scorer controllers
    for s in SEEDS:
        for (algo, dom) in pd:
            c = cfgs[f'{algo}_{dom}_meta_s{s}']; d = offline_job(c)
            for k in OFFLINE:
                for suite in ('hard', 'c16'):
                    eval_job(c, f'offline:{k}:{d}', suite, tag=k, needs_train=False, needs=[d + '/fit.json'], sk=True)
    # 3 ablations
    for s in SEEDS:
        for v in ABL:
            for (algo, dom) in pd: train_job(cfgs[f'{algo}_{dom}_{v}_s{s}'])
    # 4 trained baselines (BC+PPO waits for its BC actor)
    for s in SEEDS:
        for v in BASEL + ['bcppo']:
            for (algo, dom) in pd:
                train_job(cfgs[f'{algo}_{dom}_{v}_s{s}'])
                if v == 'bcppo': jobs[-1]['needs'] = [cfgs[f'{algo}_{dom}_bcppo_s{s}']['bc_dir'] + '/fit.json']
    # 5 evaluations of input variants / ablations / baselines
    for s in SEEDS:
        for (algo, dom) in pd:
            for v in ('value', 'novalue', 'state'):
                eval_job(cfgs[f'{algo}_{dom}_{v}_s{s}'], 'selected', 'hold', tag='gate')
                eval_job(cfgs[f'{algo}_{dom}_{v}_s{s}'], 'selected', 'c16', tag='gate')
            for v in ('h1', 'h10', 'wide512', 'noisy', 'longgae', 'rhybrid', 'rneutral', 'dqn', 'bcppo'):
                eval_job(cfgs[f'{algo}_{dom}_{v}_s{s}'], 'selected', 'hold', tag='gate')
            eval_job(cfgs[f'{algo}_{dom}_noisy_s{s}'], 'selected', 'noise', tag='gate')
            for v in BASEL + ['bcppo']: eval_job(cfgs[f'{algo}_{dom}_{v}_s{s}'], 'selected', 'c16', tag='gate')
    ids = [j['id'] for j in jobs]; assert len(ids) == len(set(ids))
    (S / 'queue').mkdir(exist_ok=True)
    (S / 'queue' / 'jobs_full.json').write_text(json.dumps(jobs, indent=1))
    print(len(cfgs), 'configs;', len(jobs), 'jobs;', sum(j['id'].startswith('T_') for j in jobs), 'train;',
          sum(j['id'].startswith('O_') for j in jobs), 'offline;', sum(j['id'].startswith('E_') for j in jobs), 'eval')


if __name__ == '__main__':
    main()
