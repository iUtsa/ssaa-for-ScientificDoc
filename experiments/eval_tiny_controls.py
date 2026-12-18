"""Test-time structure controls for the 12M SSAA models (tiny_runs/M4_n10200_seed*/best.pt), plus the
matching as-trained evaluation, on the same five test sets as eval_medium.py.
Output: experiments/results/tiny_struct_controls.json, keyed 'M4_seed<s>[/neutral|/shuffled]'."""
import json, os, sys
import torch
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_medium as E  # sets the working directory and paths
A = E.A
OUT = 'experiments/results/tiny_struct_controls.json'

dev = torch.device('cuda')
meta = json.load(open('ablation_data/meta.json'))
loaders = {k: DataLoader(A.AblationDataset(p, meta['seq_len']), batch_size=8, shuffle=False, collate_fn=A.collate_fn)
           for k, p in E.SETS.items()}
res = {}
for s in (42, 123, 7):
    cfg = A.AblationConfig(); cfg.vocab_size, cfg.max_seq_len = meta['vocab_size'], meta['seq_len']
    model = A.AblationModel(cfg, 'M4')
    model.load_state_dict(torch.load(f'experiments/tiny_runs/M4_n10200_seed{s}/best.pt', map_location='cpu', weights_only=True))
    model.to(dev).eval()
    for m in (None, 'neutral', 'shuffled'):
        key = f'M4_seed{s}' + (f'/{m}' if m else '')
        res[key] = {k: E.evaluate(model, ld, dev, m) for k, ld in loaders.items()}
        print(key, {k: round(r['ppl'], 3) for k, r in res[key].items()}, flush=True)
json.dump(res, open(OUT, 'w'))
