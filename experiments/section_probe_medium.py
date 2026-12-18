"""Section-identification probe for the 206M models (M1-M4, 3 seeds, best.pt).

Same protocol as the 12M probe (section_probe_12m.py): frozen final-layer states, logistic-regression
probe trained on 64 random tokens from each of 1,000 arXiv training documents, tested on all eligible
tokens of the arXiv and PubMed test sets, 5 probe runs per checkpoint.
"""
import json, os, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'experiments'))
import ablation_study as A  # noqa: E402
from section_probe import features, train_probe, scores  # noqa: E402

OUT = 'experiments/results/section_probe_medium.json'
DEV = torch.device('cuda')


def main():
    meta = json.load(open('ablation_data/meta.json'))
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    tests = {'arxiv_test': 'ablation_data/test.pt', 'pubmed_clean': 'experiments/eval_data/pubmed_clean.pt'}
    for s in [42, 123, 7]:
        for v in ['M1', 'M2', 'M3', 'M4']:
            run = f'{v}_seed{s}'
            if run in res:
                continue
            cfg = A.AblationConfig.medium(); cfg.vocab_size, cfg.max_seq_len = meta['vocab_size'], meta['seq_len']
            model = A.AblationModel(cfg, v)
            model.load_state_dict(torch.load(f'medium_runs/{run}/best.pt', map_location='cpu', weights_only=True))
            model.to(DEV).eval()
            test_feats = {k: features(model, p) for k, p in tests.items()}
            out = {k: [] for k in tests}
            for ps in range(5):
                Xtr, Ytr = features(model, 'ablation_data/train.pt', n_docs=1000, per_doc=64, seed=ps)
                clf = train_probe(Xtr, Ytr, seed=ps)
                for k, (X, Y) in test_feats.items():
                    out[k].append(scores(clf(X), Y))
            out['majority_baseline'] = {k: (Y == Y.mode().values).float().mean().item() for k, (X, Y) in test_feats.items()}
            res[run] = out
            print(run, {k: round(sum(r['acc'] for r in out[k]) / 5, 4) for k in tests}, flush=True)
            json.dump(res, open(OUT, 'w'), indent=1)
            del model, test_feats; torch.cuda.empty_cache()
    print('PROBE_DONE', flush=True)


if __name__ == '__main__':
    main()
