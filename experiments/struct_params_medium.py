"""Learned SSAA structural parameters per layer, 206M models (medium_runs/M4_seed{42,123,7}/best.pt).
Writes experiments/results/ssaa_struct_params_medium.json. Initial values: alpha 0, beta 0.5, gamma 0.3."""
import json, os
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
vals = {}
for s in [42, 123, 7]:
    sd = torch.load(f'medium_runs/M4_seed{s}/best.pt', map_location='cpu', weights_only=True)
    n = 1 + max(int(k.split('.')[1]) for k in sd if k.startswith('layers.'))
    r = {k: [] for k in ['gamma', 'beta', 'alpha_abstract', 'alpha_intro']}
    for l in range(n):
        p = f'layers.{l}.attention.'
        r['gamma'].append(sd[p + 'citation_weight'].item())
        r['beta'].append(sd[p + 'boundary_bonus'].item())
        a = sd[p + 'section_importance']
        r['alpha_abstract'].append(a[0].item()); r['alpha_intro'].append(a[1].item())
    vals[s] = r
json.dump(vals, open('experiments/results/ssaa_struct_params_medium.json', 'w'), indent=1)
for s, r in vals.items():
    print(s, {k: [round(x, 3) for x in v] for k, v in r.items()})
