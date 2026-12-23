"""Offline baselines around the main SDRL gate (port of the original offline/pipeline.py to the suite GateEnv).

  build --config configs/<algo>_<dom>_meta_s<seed>.json --out offline/<name> [--workers 16] [--smoke]
    1 collect (Medium only; teacher = that config's selected main gate):
        teacher data : 300 episodes, behavior = teacher
        score data   : 450 episodes, behavior per episode uniformly from expert 0 / expert 1 / random gate / teacher
      per decision : gate input x (the teacher's own input groups), teacher label, executed action,
                     block env reward, MC continuation return (reward/1000, gamma .999 per block).
                     The MC label is the recorded behavior's continuation, not an action counterfactual.
    2 fit (sklearn 1.7.2):
        BC           : MLP 256x256 Tanh, Adam 3e-4, 50 epochs, batch 2048, train mean/std, clip +-10,
                       epoch selected by whole-episode validation cross entropy (episode % 5 == 0)
        teacher tree : depth 3/5/8/12/16, min_leaf 20, best validation accuracy (ties -> shallower)
        MC scorers   : 5 ExtraTrees (32 trees, max_depth 14, min_leaf 8), whole-episode bootstrap per member
  Evaluation choosers (gate_env.init_eval): offline:bc|tree|mc1|mcvote|mcboot:<dir>.
  No Hard or C16 case is read here.
"""
import argparse, hashlib, json, multiprocessing as mp, pickle, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import gate_env as G

SEED_BASE = {'teacher': (1870000000, 1871000000), 'score': (1870500000, 1871500000)}  # disjoint from Hard/dev/C16
BEHAVIOR_SEED = 1874000000
GAMMA = .999
BEHAVIORS = ('expert0', 'expert1', 'random', 'teacher')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, v):
    p = Path(p); t = p.with_name(p.name + '.tmp'); t.write_text(json.dumps(v, indent=1)); t.replace(p)


def offset(cfg): return (100000 if cfg['domain'] == 'aero' else 0) + 10000 * int(cfg['seed'])


def case_for(cfg, kind, ep):
    s, r = SEED_BASE[kind]; o = offset(cfg)
    return dict(id=f'offline_{kind}_{cfg["domain"]}_s{cfg["seed"]}_{ep:04d}', case_id=ep, domain=cfg['domain'],
                band='medium', scenario_seed=s + o + ep, reset_seed=r + o + ep)


_W = {}


def _init(cfg, teacher):
    torch.set_num_threads(1)
    g = G.GateEnv(dict(cfg, method='discrete'), 'medium', 0, 0)
    _W.update(g=g, cfg=cfg, teach=G.load_chooser(cfg, teacher, g))


def _episode(item):
    kind, ep = item; g, cfg = _W['g'], _W['cfg']
    rng = np.random.default_rng(BEHAVIOR_SEED + offset(cfg) + (5000 if kind == 'score' else 0) + ep)
    behavior = 'teacher' if kind == 'teacher' else BEHAVIORS[int(rng.integers(4))]
    f, _ = g.reset(options=dict(case=case_for(cfg, kind, ep)))
    xs, labels, acts, rew, ticks = [], [], [], [], []
    while True:
        label = int(np.asarray(_W['teach'](f)).item())
        a = {'teacher': label, 'expert0': 0, 'expert1': 1}.get(behavior)
        if a is None: a = int(rng.integers(2))
        xs.append(np.asarray(f, np.float32).copy()); labels.append(label); acts.append(a)
        before = g.ret
        f, _, done, _, info = g.step(a)
        rew.append((g.ret - before) / 1000.); ticks.append(info['ticks'])
        if done: break
    ret, acc = [], 0.
    for r in reversed(rew): acc = r + GAMMA * acc; ret.append(acc)
    return dict(kind=kind, ep=ep, behavior=behavior, x=np.stack(xs), teacher=np.asarray(labels, np.int64),
                action=np.asarray(acts, np.int64), block_reward=np.asarray(rew, np.float32),
                block_steps=np.asarray(ticks, np.int64), mc_return=np.asarray(ret[::-1], np.float32),
                summary=dict(info['gate_episode'], episode=ep, behavior=behavior, case=case_for(cfg, kind, ep)))


def collect(cfg, out, n_teacher, n_score, workers):
    teacher = json.loads((Path(cfg['output']) / 'selected_checkpoint.json').read_text())['checkpoint']
    items = [('teacher', e) for e in range(n_teacher)] + [('score', e) for e in range(n_score)]
    t = time.time()
    with mp.get_context('forkserver').Pool(workers, initializer=_init, initargs=(cfg, teacher)) as pool:
        rows = pool.map(_episode, items, chunksize=1)
    info = dict(config=cfg['name'], teacher=teacher, teacher_model_sha256=sha(Path(teacher) / 'model.zip'),
                inputs=cfg['inputs'], wall_s=round(time.time() - t, 1), mc_label='behavior continuation return/1000, gamma .999 per block')
    for kind in ('teacher', 'score'):
        rs = [r for r in rows if r['kind'] == kind]
        arr = {k: np.concatenate([r[k] for r in rs]) for k in ('x', 'teacher', 'action', 'block_reward', 'block_steps', 'mc_return')}
        arr['episode'] = np.concatenate([np.full(len(r['teacher']), r['ep'], np.int64) for r in rs])
        arr['decision'] = np.concatenate([np.arange(len(r['teacher']), dtype=np.int64) for r in rs])
        np.savez_compressed(out / f'{kind}.npz', **arr)
        (out / f'{kind}_episodes.jsonl').write_text(''.join(json.dumps(r['summary']) + '\n' for r in rs))
        info[kind] = dict(episodes=len(rs), decisions=int(len(arr['x'])), physical_steps=int(arr['block_steps'].sum()),
                          data_sha256=sha(out / f'{kind}.npz'),
                          success_by_behavior={b: [sum(r['summary']['success'] for r in rs if r['behavior'] == b),
                                                   sum(r['behavior'] == b for r in rs)] for b in sorted({r['behavior'] for r in rs})})
    write(out / 'collect.json', info)
    return info


def fit(cfg, out, epochs):
    import sklearn
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import ExtraTreesRegressor
    t = time.time(); seed = int(cfg['seed'])
    data = dict(np.load(out / 'teacher.npz')); score = dict(np.load(out / 'score.npz'))
    train = data['episode'] % 5 != 0; val = ~train; assert train.any() and val.any()
    mean = data['x'][train].mean(0); std = data['x'][train].std(0) + 1e-6
    xx = np.clip((data['x'] - mean) / std, -10, 10).astype(np.float32)
    tx, ty = torch.from_numpy(xx[train]), torch.from_numpy(data['teacher'][train])
    vx, vy = torch.from_numpy(xx[val]), torch.from_numpy(data['teacher'][val])
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    gen = torch.Generator().manual_seed(seed); dim = xx.shape[1]
    net = nn.Sequential(nn.Linear(dim, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 2))
    opt = torch.optim.Adam(net.parameters(), lr=3e-4); best = (float('inf'), None, 0, 0.); hist = []
    for epoch in range(epochs):
        net.train(); tot = 0.; n = 0
        for idx in torch.randperm(len(tx), generator=gen).split(2048):
            loss = nn.functional.cross_entropy(net(tx[idx]), ty[idx]); opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(idx); n += len(idx)
        net.eval()
        with torch.no_grad():
            lg = net(vx); vl = float(nn.functional.cross_entropy(lg, vy)); acc = float((lg.argmax(-1) == vy).float().mean())
        hist.append(dict(epoch=epoch + 1, train_ce=tot / n, val_ce=vl, val_acc=acc))
        if vl < best[0]: best = (vl, {k: v.detach().clone() for k, v in net.state_dict().items()}, epoch + 1, acc)
    torch.save(dict(model=best[1], dim=dim, mean=mean, std=std, selected_epoch=best[2], val_ce=best[0], val_acc=best[3],
                    train_samples=int(train.sum()), domain=cfg['domain'], seed=seed, teacher_config=cfg['name']), out / 'bc.pt')
    opts = []
    for depth in (3, 5, 8, 12, 16):
        tr = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, random_state=seed).fit(data['x'][train], data['teacher'][train])
        opts.append((float(tr.score(data['x'][val], data['teacher'][val])), depth, tr))
    tacc, tdepth, tree = max(opts, key=lambda v: (v[0], -v[1]))
    (out / 'teacher_tree.pkl').write_bytes(pickle.dumps(tree, pickle.HIGHEST_PROTOCOL))
    feats = np.column_stack((score['x'], score['action'])).astype(np.float32)
    s_train = score['episode'] % 5 != 0; s_val = ~s_train; eps = np.unique(score['episode'][s_train])
    brng = np.random.default_rng(1876000000 + offset(cfg)); members = []; ev = []
    for m in range(5):
        ids, cnt = np.unique(brng.choice(eps, size=len(eps), replace=True), return_counts=True); mult = dict(zip(ids.tolist(), cnt.tolist()))
        w = np.asarray([mult.get(int(e), 0) for e in score['episode']], np.float64); mask = w > 0
        reg = ExtraTreesRegressor(n_estimators=32, max_depth=14, min_samples_leaf=8, random_state=seed * 100 + m, n_jobs=1)
        reg.fit(feats[mask], score['mc_return'][mask], sample_weight=w[mask]); members.append(reg)
        ev.append(dict(member=m, val_mse=float(np.mean((reg.predict(feats[s_val]) - score['mc_return'][s_val]) ** 2)),
                       distinct_episodes=len(mult)))
    (out / 'scorers.pkl').write_bytes(pickle.dumps(members, pickle.HIGHEST_PROTOCOL))
    rep = dict(config=cfg['name'], versions=dict(numpy=np.__version__, torch=torch.__version__, sklearn=sklearn.__version__),
               teacher_train_samples=int(train.sum()), teacher_val_samples=int(val.sum()),
               score_train_samples=int(s_train.sum()), score_val_samples=int(s_val.sum()),
               bc=dict(selected_epoch=best[2], val_ce=best[0], val_acc=best[3], epochs=hist),
               teacher_tree=dict(selected_depth=tdepth, val_acc=tacc, candidates=[dict(depth=d, val_acc=a) for a, d, _ in opts]),
               scorers=ev, teacher_label_share=float(data['teacher'].mean()),
               artifacts={n: sha(out / n) for n in ('bc.pt', 'teacher_tree.pkl', 'scorers.pkl')}, wall_s=round(time.time() - t, 1))
    write(out / 'fit.json', rep)
    return rep


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build'); b.add_argument('--config', required=True); b.add_argument('--out', required=True)
    b.add_argument('--workers', type=int, default=16); b.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text()); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    n_t, n_s, ep = (10, 12, 3) if a.smoke else (300, 450, 50)
    info = collect(cfg, out, n_t, n_s, a.workers)
    print(json.dumps({k: info[k] for k in ('teacher', 'score')}), flush=True)
    rep = fit(cfg, out, ep)
    print(json.dumps({k: rep[k] for k in ('bc', 'teacher_tree', 'scorers')}, default=str)[:2000], flush=True)


if __name__ == '__main__':
    main()
