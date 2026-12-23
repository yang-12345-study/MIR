"""Pack finished suite results (no per-case rows) into one json.  usage: python pack.py <suite_root> <out>"""
import json, sys, glob, os
from pathlib import Path
S = Path(sys.argv[1]); out = dict(runs={}, evals={}, offline={})
for f in sorted(glob.glob(str(S / 'runs/*/hard_test.json'))):
    n = Path(f).parent.name
    if 'smoke' in n or 'stale' in n: continue
    h = json.load(open(f)); st = json.load(open(Path(f).parent / 'state.json')); b = json.load(open(Path(f).parent / 'medium_dev_baselines.json'))
    out['runs'][n] = dict(gate=h['gate']['success'], O=h['O01']['success'], P=h['P04']['success'], oracle=h['oracle'], cases=h['hard_cases'],
                          sw=h['gate'].get('mean_switches'), share=h['gate'].get('expert_step_share'), sel=h['selected']['task_steps'], dev=h['selected']['score'][0],
                          flips=h.get('reproduction_flips'), vector=h['vectors']['gate'], wall=st.get('wall_s'),
                          devO=b['O01']['success'], devP=b['P04']['success'], devOr=b['oracle'], hist=[(d['task_steps'], d['success']) for d in st.get('development', [])])
for f in sorted(glob.glob(str(S / 'evals/*/*.json'))):
    d = json.load(open(f)); n = Path(f).parent.name; assert d['limit'] == 0
    out['evals'][n + '/' + Path(f).stem] = {k: dict(s=v['success'], n=v['cases'], sw=v['mean_switches'], flags=v['flags'], vector=v['vector']) for k, v in d['cells'].items()}
for f in sorted(glob.glob(str(S / 'offline/*/fit.json'))):
    if not (Path(f).parent / 'collect.json').exists(): continue  # fit copied from another host
    d = json.load(open(f)); out['offline'][Path(f).parent.name] = dict(bc=d['bc']['val_acc'], tree=d['teacher_tree']['val_acc'], depth=d['teacher_tree']['selected_depth'], share=d['teacher_label_share'])
json.dump(out, open(sys.argv[2], 'w')); print(len(out['runs']), len(out['evals']), len(out['offline']))
