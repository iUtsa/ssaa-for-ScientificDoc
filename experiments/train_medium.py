"""Train a 206M model (medium config) with the same loop and settings as ablation_study.train_variant.

  * optional activation checkpointing per layer (--ckpt): recomputes activations in the backward pass;
    the dropout RNG state is restored, so results are the same as without it, but memory is much lower
  * output in medium_runs/<variant>_seed<seed>; full state saved after every epoch so an interrupted
    run resumes exactly (model, optimizer, scheduler, RNG, log)
  * --bench N: time N training steps and report peak memory, then exit

Settings: 14 layers, hidden 896, 15 epochs, batch 8, lr 1e-4, weight decay 0.01, warmup 300,
cosine decay, grad clip 1.0, validation every 100 steps, best.pt by lowest validation loss, fp32.
"""
import argparse, json, math, os, sys, time
import torch
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import ablation_study as A  # noqa: E402


def ckpt_forward(self, input_ids, structure_info=None):
    B, S = input_ids.shape
    h = self.dropout(self.token_emb(input_ids))
    causal = torch.triu(torch.full((S, S), float('-inf'), device=input_ids.device), diagonal=1)[None, None]
    for layer in self.layers:
        if self.training and torch.is_grad_enabled():
            h = checkpoint(layer, h, structure_info, causal, use_reentrant=False)
        else:
            h = layer(h, structure_info, causal)
    return self.lm_head(self.norm(h))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variant', required=True, choices=['M1', 'M2', 'M3', 'M4'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--ckpt', action='store_true')
    p.add_argument('--bench', type=int, default=0)
    args = p.parse_args()

    dev = torch.device('cuda')
    torch.manual_seed(args.seed); torch.cuda.manual_seed(args.seed)
    meta = json.load(open('ablation_data/meta.json'))
    cfg = A.AblationConfig.medium()
    cfg.vocab_size, cfg.max_seq_len = meta['vocab_size'], meta['seq_len']
    cfg.epochs, cfg.batch_size, cfg.lr = args.epochs, args.batch_size, args.lr
    model = A.AblationModel(cfg, variant=args.variant).to(dev)
    if args.ckpt:
        model.forward = ckpt_forward.__get__(model)
    print(f'{args.variant} seed {args.seed} params {model.num_parameters():,} ckpt={args.ckpt}', flush=True)

    train_ds = A.AblationDataset('ablation_data/train.pt', cfg.max_seq_len)
    val_ds = A.AblationDataset('ablation_data/val.pt', cfg.max_seq_len)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0, collate_fn=A.collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0, collate_fn=A.collate_fn)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    total = cfg.epochs * len(train_loader)

    def lr_lambda(step):
        if step < cfg.warmup_steps:
            return step / max(cfg.warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * (step - cfg.warmup_steps) / max(total - cfg.warmup_steps, 1)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    out = f'medium_runs/{args.variant}_seed{args.seed}'
    os.makedirs(out, exist_ok=True)
    log = {'train_loss': [], 'val_loss': [], 'val_ppl': [], 'steps': [], 'val_steps': [], 'elapsed_prev': 0.0}
    step, best, start_epoch = 0, float('inf'), 0
    state_path = f'{out}/state.pt'
    if os.path.exists(state_path) and not args.bench:
        st = torch.load(state_path, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        torch.set_rng_state(st['rng']); torch.cuda.set_rng_state(st['cuda_rng'])
        log, step, best, start_epoch = st['log'], st['step'], st['best'], st['epoch'] + 1
        print(f'resumed after epoch {start_epoch} (step {step})', flush=True)

    def validate():
        model.eval(); tot, n = 0.0, 0
        with torch.no_grad():
            for vb in val_loader:
                vs = {k: v.to(dev) for k, v in vb['structure_info'].items()} if 'structure_info' in vb else None
                tot += model.compute_loss(vb['input_ids'].to(dev), vs).item(); n += 1
        model.train()
        return tot / max(n, 1)

    t0, base = time.time(), log['elapsed_prev']
    model.train()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch, cfg.epochs):
        for batch in train_loader:
            ids = batch['input_ids'].to(dev)
            si = {k: v.to(dev) for k, v in batch['structure_info'].items()} if 'structure_info' in batch else None
            loss = model.compute_loss(ids, si)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            log['train_loss'].append(loss.item()); log['steps'].append(step)
            if args.bench and step == 3:
                torch.cuda.synchronize(); tb = time.time()
            if args.bench and step == 3 + args.bench:
                torch.cuda.synchronize()
                dt = (time.time() - tb) / args.bench
                tv = time.time(); validate(); torch.cuda.synchronize(); dv = time.time() - tv
                print(json.dumps({'sec_per_step': dt, 'sec_per_val': dv, 'peak_alloc_GB': torch.cuda.max_memory_allocated() / 2**30,
                                  'est_hours_total': (dt * total + dv * (total // cfg.eval_every)) / 3600}), flush=True)
                return
            if step % 25 == 0:
                print(f'[{args.variant}] step {step}/{total} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} '
                      f'{(time.time() - t0) / 3600:.2f}h', flush=True)
            if step % cfg.eval_every == 0:
                v = validate()
                log['val_loss'].append(v); log['val_ppl'].append(math.exp(min(v, 20))); log['val_steps'].append(step)
                print(f'[{args.variant}] VAL step {step} loss {v:.4f} ppl {math.exp(min(v, 20)):.2f}', flush=True)
                if v < best:
                    best = v; torch.save(model.state_dict(), f'{out}/best.pt')
        log['elapsed_prev'] = base + time.time() - t0
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(), 'log': log,
                    'step': step, 'best': best, 'epoch': epoch}, state_path + '.tmp')
        os.replace(state_path + '.tmp', state_path)
        print(f'epoch {epoch + 1} done, state saved', flush=True)
    torch.save(model.state_dict(), f'{out}/final.pt')
    log.update({'total_time': base + time.time() - t0, 'best_val_loss': best,
                'best_val_ppl': math.exp(min(best, 20)), 'num_params': model.num_parameters(),
                'variant': args.variant, 'seed': args.seed, 'activation_checkpointing': args.ckpt})
    json.dump(log, open(f'{out}/log.json', 'w'))
    os.remove(state_path)
    print('done', flush=True)


if __name__ == '__main__':
    main()
