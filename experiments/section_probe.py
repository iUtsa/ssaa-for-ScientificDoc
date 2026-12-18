"""Section-identification probe utilities (used by section_probe_12m.py and section_probe_medium.py).

Protocol:
  * frozen model, final-layer hidden states (after the final RMSNorm)
  * token-level labels = section of the token (abstract / intro / methods / results / conclusion);
    untagged tokens, padding and the section-marker tokens themselves are excluded
  * logistic-regression probe trained on tokens from 1,000 arXiv TRAIN documents
    (64 random tokens per document), evaluated on all eligible tokens of arXiv test and PubMed-clean
  * 5 probe runs (different token subsamples / inits) per checkpoint; we report accuracy and macro-F1
  * NOTE: >97% of in-window tokens are abstract/intro (see eval_set_stats.json), so this is in effect
    an abstract-vs-introduction discrimination task; we therefore also report the majority baseline.
"""
import json, os, sys
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from ablation_study import AblationConfig, AblationModel  # noqa: E402

LABELS = {0: 0, 1: 1, 3: 2, 5: 3, 7: 4}           # section id -> class index
MARKER_IDS = {4, 5, 6, 7, 8}                         # <abstract> ... <conclusion> tokens
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@torch.no_grad()
def hidden(model, ids, si):
    B, S = ids.shape
    h = model.token_emb(ids)
    causal = torch.triu(torch.full((S, S), float('-inf'), device=ids.device), diagonal=1)[None, None]
    for layer in model.layers:
        h = layer(h, si, causal)
    return model.norm(h)


def features(model, path, n_docs=None, per_doc=None, seed=0):
    d = torch.load(path, weights_only=False)
    ids_all, sinfo = d['input_ids'], d['structure_info']
    n = len(ids_all) if n_docs is None else min(n_docs, len(ids_all))
    g = torch.Generator().manual_seed(seed)
    X, Y = [], []
    for s in range(0, n, 8):
        idx = range(s, min(s + 8, n))
        ids = torch.stack([ids_all[i][:512] for i in idx]).to(DEV)
        si = {k: torch.stack([sinfo[k][i][:512] for i in idx]).to(DEV) for k in sinfo}
        H = hidden(model, ids, si).float().cpu()
        sec, tok = si['section_ids'].cpu(), ids.cpu()
        for b in range(len(idx)):
            ok = torch.tensor([(int(sc) in LABELS) and int(t) != 0 and int(t) not in MARKER_IDS
                               for sc, t in zip(sec[b], tok[b])])
            pos = ok.nonzero().squeeze(-1)
            if per_doc is not None and len(pos) > per_doc:
                pos = pos[torch.randperm(len(pos), generator=g)[:per_doc]]
            X.append(H[b, pos]); Y.append(torch.tensor([LABELS[int(sec[b, p])] for p in pos]))
    return torch.cat(X), torch.cat(Y)


def train_probe(X, Y, seed, epochs=300):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-5
    W = torch.nn.Linear(X.size(1), 5).to(DEV)
    opt = torch.optim.Adam(W.parameters(), lr=1e-2, weight_decay=1e-4)
    Xs, Ys = ((X - mu) / sd).to(DEV), Y.to(DEV)
    for _ in range(epochs):
        opt.zero_grad(); F.cross_entropy(W(Xs), Ys).backward(); opt.step()
    return lambda Z: W(((Z - mu) / sd).to(DEV)).argmax(-1).cpu()


def scores(pred, Y):
    acc = (pred == Y).float().mean().item()
    f1s = []
    for c in Y.unique():
        tp = ((pred == c) & (Y == c)).sum().item(); fp = ((pred == c) & (Y != c)).sum().item()
        fn = ((pred != c) & (Y == c)).sum().item()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return {'acc': acc, 'macro_f1': sum(f1s) / len(f1s), 'n': len(Y)}


