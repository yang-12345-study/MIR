"""Zero-residual baseline on Hard cases: pn_residual structure with residual action fixed to 0."""
import sys, json, types, multiprocessing as mp
CODE, OUT, W = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, CODE)
import numpy as np
import eval_hard as H
class Ident:
    def normalize_obs(self, x): return x
def init(dom):
    H._A = types.SimpleNamespace(domain=dom, structure='pn_residual'); H._POL = lambda x: np.zeros(2); H._NORM = Ident()
res = {}
for dom in ['3d', 'aero']:
    cases = [c for c in json.load(open(f'{CODE}/hard_cases.json')) if c['domain'] == dom]
    with mp.get_context('fork').Pool(W, initializer=init, initargs=(dom,)) as p:
        rows = p.map(H.one_case, cases, chunksize=4)
    res[dom] = dict(v=''.join(str(r['success']) for r in rows), flag=[r['flag'] for r in rows], steps=[r['steps'] for r in rows])
    print(dom, sum(r['success'] for r in rows), flush=True)
json.dump(res, open(OUT, 'w'))
