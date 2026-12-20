"""Remote: summarize every candidate run under a round directory (read-only). Prints one JSON line."""
import csv, json, os, sys, collections
root = sys.argv[1]; out = {}
for name in sorted(os.listdir(os.path.join(root, 'runs'))):
    d = os.path.join(root, 'runs', name); r = dict(done=os.path.exists(d + '/completed.json'))
    try: r['state'] = json.load(open(d + '/state.json')).get('phase')
    except Exception: r['state'] = None
    try: r['validation'] = [dict(steps=int(x['physical_steps']), successes=int(x['successes'])) for x in csv.DictReader(open(d + '/validation.csv'))]
    except Exception: r['validation'] = []
    if r['done']: r['completed'] = json.load(open(d + '/completed.json'))
    eps = []
    try:
        with open(d + '/episodes_w0.jsonl') as f: eps = [json.loads(l) for l in f.readlines()[-300:]]
    except Exception: pass
    if eps:
        ends = collections.Counter(e['end'] for e in eps); comp = collections.defaultdict(float)
        for e in eps:
            for k, v in e['comp'].items(): comp[k] += v / len(eps)
        r['episodes'] = dict(n=len(eps), end_fraction={k: round(v / len(eps), 3) for k, v in ends.items()},
                             mean_steps=round(sum(e['steps'] for e in eps) / len(eps), 1), mean_return=round(sum(e['ret'] for e in eps) / len(eps), 3),
                             mean_components=dict((k, round(v, 3)) for k, v in comp.items()), reward_errors=eps[-1].get('errors', 0))
    try:
        rows = list(csv.DictReader(open(d + '/training.csv'))); r['physical_steps'] = int(rows[-1]['physical_steps']) if rows else 0
    except Exception: r['physical_steps'] = 0
    out[name] = r
print('LLMR' + json.dumps(out))
