"""Closed-loop choosers for the offline baselines fitted by offline.py (input = the teacher gate's raw input x).

  bc     : argmax of the BC MLP on clip((x - mean) / std, +-10)
  tree   : teacher decision tree on raw x
  mc1    : scorer member 0, argmax over a in {0, 1} of Q(x, a)            (ties -> expert 0)
  mcvote : majority of the 5 members' argmax                              (5 voters, no ties)
  mcboot : argmax of the 5-member mean                                    (ties -> expert 0)
"""
import pickle
from pathlib import Path
import numpy as np
import torch
from torch import nn


def load(kind, path):
    d = Path(path)
    if kind == 'bc':
        data = torch.load(d / 'bc.pt', map_location='cpu', weights_only=False); dim = data['dim']
        net = nn.Sequential(nn.Linear(dim, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 2))
        net.load_state_dict(data['model']); net.eval()
        mean, std = np.asarray(data['mean'], np.float32), np.asarray(data['std'], np.float32)

        def bc(x):
            z = np.clip((np.asarray(x, np.float32) - mean) / std, -10, 10)[None]
            with torch.no_grad(): return int(net(torch.as_tensor(z)).argmax())
        return bc
    if kind == 'tree':
        tree = pickle.loads((d / 'teacher_tree.pkl').read_bytes())
        return lambda x: int(tree.predict(np.asarray(x, np.float32)[None])[0])
    members = pickle.loads((d / 'scorers.pkl').read_bytes())
    if kind == 'mc1': members = members[:1]

    def q(x):
        x = np.asarray(x, np.float32)
        z = np.stack([np.r_[x, np.float32(0.)], np.r_[x, np.float32(1.)]]).astype(np.float32)
        return np.stack([m.predict(z) for m in members])  # (members, 2)
    if kind == 'mc1': return lambda x: int(np.argmax(q(x)[0]))
    if kind == 'mcvote': return lambda x: int(np.argmax(q(x), axis=1).sum() >= 3)
    if kind == 'mcboot': return lambda x: int(np.argmax(q(x).mean(0)))
    raise KeyError(kind)
