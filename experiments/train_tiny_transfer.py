"""Train one 12M model (one variant, one seed) and evaluate the validation set and all
transfer sets after every epoch.

Optimiser, schedule and 15-epoch budget follow ablation_study.train_variant. --n_train trains on a
fixed random subset of the training documents (data-scaling runs).

Usage: python experiments/train_tiny_transfer.py --variant M4 --seed 42 [--n_train 10200]
"""
import argparse, json, math, os, sys, time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import ablation_study as A  # noqa: E402

EVAL_SETS = {'val': 'ablation_data/val.pt',
             'arxiv_test': 'ablation_data/test.pt',
             'physics_clean': 'experiments/eval_data/physics_clean.pt',
             'arxiv_cs_heldout': 'experiments/eval_data/arxiv_cs_heldout.pt',
             'arxiv_math_heldout': 'experiments/eval_data/arxiv_math_heldout.pt',
             'pubmed_clean': 'experiments/eval_data/pubmed_clean.pt'}
PER_DOC_SETS = ('arxiv_test', 'pubmed_clean')


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    tot, n, per_doc = 0.0, 0, []
    for b in loader:
        ids = b['input_ids'].to(dev)
        si = {k: v.to(dev) for k, v in b['structure_info'].items()}
        logits = model(ids, si)[:, :-1].float()
        lab = ids[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lab.reshape(-1), ignore_index=0,
                              reduction='none').view(lab.shape)
        m = (lab != 0).float()
        tot += (nll * m).sum().item(); n += int(m.sum().item())
        per_doc += ((nll * m).sum(1) / m.sum(1).clamp(min=1)).tolist()
    model.train()
    return tot / n, per_doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True, choices=['M1', 'M2', 'M3', 'M4'])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--n_train', type=int, default=10200)
    ap.add_argument('--epochs', type=int, default=15)
    args = ap.parse_args()
    out_dir = f'experiments/tiny_runs/{args.variant}_n{args.n_train}_seed{args.seed}'
    if os.path.exists(f'{out_dir}/log.json'):
        print('done already', out_dir); return
    os.makedirs(out_dir, exist_ok=True)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed); torch.cuda.manual_seed(args.seed)
    meta = json.load(open('ablation_data/meta.json'))
    cfg = A.AblationConfig(); cfg.vocab_size, cfg.max_seq_len, cfg.epochs = meta['vocab_size'], meta['seq_len'], args.epochs
    model = A.AblationModel(cfg, args.variant).to(dev)

    train_ds = A.AblationDataset('ablation_data/train.pt', cfg.max_seq_len)
    if args.n_train < len(train_ds):  # fixed subset (independent of model seed) for the data-scaling runs
        idx = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(0))[:args.n_train].tolist()
        train_ds = Subset(train_ds, idx)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=A.collate_fn)
    evals = {k: DataLoader(A.AblationDataset(p, cfg.max_seq_len), batch_size=16, collate_fn=A.collate_fn)
             for k, p in EVAL_SETS.items()}

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    total = cfg.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / cfg.warmup_steps if s < cfg.warmup_steps else
                                              0.5 * (1 + math.cos(math.pi * (s - cfg.warmup_steps) / max(total - cfg.warmup_steps, 1))))
    log = {'args': vars(args), 'num_params': model.num_parameters(),
           'epoch': [], 'train_loss': [], 'eval_nll': {k: [] for k in EVAL_SETS},
           'per_doc_nll': {k: [] for k in PER_DOC_SETS}}
    best = float('inf'); t0 = time.time()
    model.train()
    for ep in range(cfg.epochs):
        run_loss = 0.0
        for b in train_loader:
            ids = b['input_ids'].to(dev)
            si = {k: v.to(dev) for k, v in b['structure_info'].items()}
            loss = model.compute_loss(ids, si)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); run_loss += loss.item()
        log['epoch'].append(ep + 1); log['train_loss'].append(run_loss / len(train_loader))
        line = []
        for k, ld in evals.items():
            nll, pd = evaluate(model, ld, dev)
            log['eval_nll'][k].append(nll)
            if k in PER_DOC_SETS:
                log['per_doc_nll'][k].append(pd)
            line.append(f'{k}={math.exp(nll):.1f}')
        if log['eval_nll']['val'][-1] < best:
            best = log['eval_nll']['val'][-1]; log['best_epoch'] = ep + 1
            torch.save(model.state_dict(), f'{out_dir}/best.pt')
        print(f'[{args.variant} n={args.n_train} s={args.seed}] ep {ep + 1} train={log["train_loss"][-1]:.3f} ' + ' '.join(line), flush=True)
    log['total_time'] = time.time() - t0
    json.dump(log, open(f'{out_dir}/log.json', 'w'))


if __name__ == '__main__':
    main()
