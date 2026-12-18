"""Unigram Jensen-Shannon divergence (bits) between each test set and the training set.

Token ids <= 3 (padding and special control tokens) are ignored; add-one smoothing over the 32K vocabulary.
Writes experiments/results/domain_jsd.json.
"""
import json, os
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
V = 32000
SETS = {'arxiv_test': 'ablation_data/test.pt',
        'physics_clean': 'experiments/eval_data/physics_clean.pt',
        'arxiv_cs_heldout': 'experiments/eval_data/arxiv_cs_heldout.pt',
        'arxiv_math_heldout': 'experiments/eval_data/arxiv_math_heldout.pt',
        'pubmed_clean': 'experiments/eval_data/pubmed_clean.pt'}


def unigram(ids_list):
    c = np.zeros(V)
    for x in ids_list:
        x = x[x > 3].numpy(); np.add.at(c, x, 1)
    return (c + 1) / (c + 1).sum()


def jsd(p, q):
    m = (p + q) / 2
    return float(0.5 * (p * np.log2(p / m)).sum() + 0.5 * (q * np.log2(q / m)).sum())


ptr = unigram(torch.load('ablation_data/train.pt', weights_only=False)['input_ids'])
out = {k: jsd(ptr, unigram(torch.load(p, weights_only=False)['input_ids'])) for k, p in SETS.items()}
json.dump({'description': 'Jensen-Shannon divergence between unigram token distributions of each test set and '
           'the training set (first 512 tokens per document).', 'jsd': out},
          open('experiments/results/domain_jsd.json', 'w'), indent=1)
print(out)
