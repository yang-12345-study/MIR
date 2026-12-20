"""Fresh case lists for the difficulty bands (no overlap with training/validation/dev/Hard seeds)."""
import json, sys
out = []
for b, band in enumerate(['easy', 'medium', 'xhard']):
    for d, dom in enumerate(['3d', 'aero']):
        for i in range(1000):
            s = 3_300_000_000 + b * 10_000_000 + d * 1_000_000 + i
            out.append(dict(id=f'band_{band}_{dom}_{i:04d}', case_id=i, domain=dom, band=band, scenario_seed=s, reset_seed=s + 400_000_000))
json.dump(out, open(sys.argv[1], 'w'), indent=0)
print(len(out))
