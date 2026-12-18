"""Test-set evaluation of the 206M models (medium_runs/<variant>_seed<seed>, best.pt and final.pt).

Same five test sets and metric as the 12M study: token-weighted perplexity, with per-document NLL
and token counts saved for the paired bootstrap. For M4, two test-time structure controls:
  * neutral:  every token gets the same neutral section id / citation distance, no boundary flags
  * shuffled: each document is paired with the structural metadata of another document in the batch

Output: experiments/results/medium_eval.json, keyed '<run>/<ckpt>[/neutral|/shuffled]'.
"""
import json, math, os, sys, time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import ablation_study as A  # noqa: E402

SETS = {'arxiv_test': 'ablation_data/test.pt',
        'physics_clean': 'experiments/eval_data/physics_clean.pt',
        'arxiv_cs_heldout': 'experiments/eval_data/arxiv_cs_heldout.pt',
        'arxiv_math_heldout': 'experiments/eval_data/arxiv_math_heldout.pt',
        'pubmed_clean': 'experiments/eval_data/pubmed_clean.pt'}
OUT = 'experiments/results/medium_eval.json'
RUNS = [f'{v}_seed{s}' for s in (42, 123, 7) for v in ('M1', 'M2', 'M3', 'M4')]


def control(si, mode):
    if mode == 'neutral':
        return {'section_ids': torch.full_like(si['section_ids'], 10),
                'citation_distances': torch.full_like(si['citation_distances'], 5),
                'boundary_flags': torch.zeros_like(si['boundary_flags']),
                'hierarchy_positions': si['hierarchy_positions']}
    if mode == 'shuffled':  # structure of the next document in the batch
        return {k: torch.roll(v, 1, dims=0) for k, v in si.items()}
    return si


@torch.no_grad()
def evaluate(model, loader, dev, mode=None):
    tot, n, per_doc, per_tok = 0.0, 0, [], []
    for b in loader:
        ids = b['input_ids'].to(dev)
        si = control({k: v.to(dev) for k, v in b['structure_info'].items()}, mode)
        logits = model(ids, si)[:, :-1].float()
        lab = ids[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lab.reshape(-1), ignore_index=0,
                              reduction='none').view(lab.shape)
        m = (lab != 0).float()
        tot += (nll * m).sum().item(); n += int(m.sum().item())
        per_doc += ((nll * m).sum(1) / m.sum(1).clamp(min=1)).tolist()
        per_tok += m.sum(1).int().tolist()
    return {'ppl': math.exp(tot / n), 'nll': tot / n, 'n_tokens': n, 'per_doc_nll': per_doc, 'per_doc_ntok': per_tok}


def main():
    dev = torch.device('cuda')
    meta = json.load(open('ablation_data/meta.json'))
    loaders = {k: DataLoader(A.AblationDataset(p, meta['seq_len']), batch_size=8, shuffle=False,
                             collate_fn=A.collate_fn) for k, p in SETS.items()}
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for run in RUNS:
        v = run.split('_')[0]
        for ck in ('best', 'final'):
            modes = [None, 'neutral', 'shuffled'] if v == 'M4' else [None]
            todo = [m for m in modes if f'{run}/{ck}' + (f'/{m}' if m else '') not in res]
            if not todo:
                continue
            cfg = A.AblationConfig.medium(); cfg.vocab_size, cfg.max_seq_len = meta['vocab_size'], meta['seq_len']
            model = A.AblationModel(cfg, v)
            model.load_state_dict(torch.load(f'medium_runs/{run}/{ck}.pt', map_location='cpu', weights_only=True))
            model.to(dev).eval()
            for m in todo:
                key = f'{run}/{ck}' + (f'/{m}' if m else '')
                t0 = time.time()
                res[key] = {k: evaluate(model, ld, dev, m) for k, ld in loaders.items()}
                json.dump(res, open(OUT + '.tmp', 'w')); os.replace(OUT + '.tmp', OUT)
                print(key, {k: round(r['ppl'], 2) for k, r in res[key].items()}, f'({time.time() - t0:.0f}s)', flush=True)
            del model; torch.cuda.empty_cache()
    print('EVAL_DONE', flush=True)


if __name__ == '__main__':
    main()
