"""Position-only baseline for the section probe.

Predicts a token's section from its position in the 512-token window alone:
each position gets the majority section label among eligible tokens of the
same 1,000 training documents used to train the probe. Token selection
matches section_probe.py (five sections, no padding, no section markers).
"""
import json
import numpy as np
import torch

LABELS = {0: 0, 1: 1, 3: 2, 5: 3, 7: 4}
MARKER_IDS = {4, 5, 6, 7, 8}
SETS = {'arxiv': 'ablation_data/test.pt',
        'pubmed': 'experiments/eval_data/pubmed_clean.pt'}


def tokens(path, n_docs=None):
    d = torch.load(path, weights_only=False)
    ids, sec = d['input_ids'], d['structure_info']['section_ids']
    n = len(ids) if n_docs is None else min(n_docs, len(ids))
    P, Y = [], []
    for i in range(n):
        for p, (t, s) in enumerate(zip(ids[i][:512].tolist(), sec[i][:512].tolist())):
            if s in LABELS and t != 0 and t not in MARKER_IDS:
                P.append(p); Y.append(LABELS[s])
    return np.array(P), np.array(Y)


def main():
    Ptr, Ytr = tokens('ablation_data/train.pt', 1000)
    rule = np.zeros(512, dtype=int)
    for p in range(512):
        y = Ytr[Ptr == p]
        if len(y):
            rule[p] = np.bincount(y, minlength=5).argmax()
    out = {}
    for name, path in SETS.items():
        P, Y = tokens(path)
        out[name] = {'n_tokens': int(len(Y)),
                     'position_only_acc': float((rule[P] == Y).mean()),
                     'majority_acc': float(np.bincount(Y).max() / len(Y))}
        print(name, out[name])
    with open('experiments/results/position_baseline.json', 'w') as f:
        json.dump(out, f, indent=2)


if __name__ == '__main__':
    main()
