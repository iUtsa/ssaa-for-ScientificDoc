"""Result figures and summary statistics for the 12M and 206M models.

Reads only result files:
  experiments/tiny_runs/*/log.json        (12M runs)
  experiments/results/medium_eval.json    (206M test evaluation, eval_medium.py)
  experiments/results/domain_jsd.json     (test-set distance from training, compute_jsd.py)
  medium_runs/*/log.json                           (206M training curves)
Writes fig_transfer, fig_curves (.pdf/.png) and stats.json to $FIG_OUT (default figures).
"""
import json, math, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
OUT = os.environ.get('FIG_OUT', 'figures')
os.makedirs(OUT, exist_ok=True)
R = 'experiments/tiny_runs'
SEEDS = [42, 123, 7]
VARS = ['M1', 'M2', 'M3', 'M4']
NAMES = {'M1': 'Dense', 'M2': 'Fixed sparse', 'M3': 'Content sparse', 'M4': 'SSAA'}
COL = {'M1': '#6b6b6b', 'M2': '#257de0', 'M3': '#f47230', 'M4': '#00b894'}
SETS = [('arxiv_test', 'arXiv'), ('physics_clean', 'Physics'), ('arxiv_cs_heldout', 'CS'),
        ('arxiv_math_heldout', 'Math'), ('pubmed_clean', 'PubMed')]

plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'legend.frameon': False, 'pdf.fonttype': 42})


def log(v, n, s):
    return json.load(open(f'{R}/{v}_n{n}_seed{s}/log.json'))


def ppl_at_best(g, k):
    return math.exp(g['eval_nll'][k][g['best_epoch'] - 1])


stats = {}
jsd = json.load(open('experiments/results/domain_jsd.json'))['jsd']
stats['jsd'] = {k: jsd[k] for k, _ in SETS}

# ---------- tiny-scale table (mean, sd over seeds) ----------
tab = {}
for n in [10200, 5100, 2550]:
    for v in (VARS if n == 10200 else ['M3', 'M4']):
        rows = {k: [ppl_at_best(log(v, n, s), k) for s in SEEDS] for k, _ in SETS + [('val', 'val')]}
        tab[f'{v}_n{n}'] = {k: (float(np.mean(x)), float(np.std(x, ddof=1))) for k, x in rows.items()}
        tab[f'{v}_n{n}']['best_epoch'] = [log(v, n, s)['best_epoch'] for s in SEEDS]
stats['tiny'] = tab

# ---------- paired document bootstrap on tiny runs ----------
ntok = {}
for k, p in [('arxiv_test', 'ablation_data/test.pt'), ('pubmed_clean', 'experiments/eval_data/pubmed_clean.pt')]:
    ntok[k] = np.array([max(int((x[:512][1:] != 0).sum()), 1) for x in torch.load(p, weights_only=False)['input_ids']])
rng = np.random.default_rng(0)


def boot(a_var, b_var, n, k, B=2000):
    t = ntok[k]; pairs = []
    for s in SEEDS:
        a, b = log(a_var, n, s), log(b_var, n, s)
        pairs.append((np.array(a['per_doc_nll'][k][a['best_epoch'] - 1]) * t,
                      np.array(b['per_doc_nll'][k][b['best_epoch'] - 1]) * t))
    point = [1 - math.exp((nb - na).sum() / t.sum()) for na, nb in pairs]
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(t), len(t))
        bs.append(np.mean([1 - math.exp((nb[i] - na[i]).sum() / t[i].sum()) for na, nb in pairs]))
    return {'mean_pct': 100 * float(np.mean(point)), 'ci95_pct': [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))],
            'per_seed_pct': [100 * x for x in point]}


stats['bootstrap'] = {}
for n in [10200, 5100, 2550]:
    for k in ['arxiv_test', 'pubmed_clean']:
        stats['bootstrap'][f'M4_vs_M3_n{n}_{k}'] = boot('M3', 'M4', n, k)
for k in ['arxiv_test', 'pubmed_clean']:
    stats['bootstrap'][f'M3_vs_M1_n10200_{k}'] = boot('M1', 'M3', 10200, k)
    stats['bootstrap'][f'M4_vs_M1_n10200_{k}'] = boot('M1', 'M4', 10200, k)

# ---------- Figure 1: relative perplexity change vs dense, per test set, (a) 12M (b) 206M ----------
MED = json.load(open('experiments/results/medium_eval.json'))


def med_ppl(v, s, k):
    return MED[f'{v}_seed{s}/best'][k]['ppl']


fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.3), sharex=True)
x = np.arange(len(SETS)); w = 0.25
for ax, scale, get in [(axs[0], '12M', lambda v, s, k: ppl_at_best(log(v, 10200, s), k)), (axs[1], '206M', med_ppl)]:
    for j, v in enumerate(['M2', 'M3', 'M4']):
        means, sds = [], []
        for k, _ in SETS:
            rel = [100 * (get(v, s, k) / get('M1', s, k) - 1) for s in SEEDS]
            means.append(np.mean(rel)); sds.append(np.std(rel, ddof=1))
        stats.setdefault('rel_vs_dense', {}).setdefault(scale, {})[v] = dict(zip([k for k, _ in SETS], zip(means, sds)))
        ax.bar(x + (j - 1) * w, means, w * 0.9, yerr=sds, color=COL[v], label=f'{v} {NAMES[v]}',
               error_kw={'elinewidth': 0.6, 'capsize': 1.5, 'capthick': 0.6}, hatch=['', '', '////'][j],
               edgecolor='white', linewidth=0.3)
    ax.axhline(0, color='#333333', linewidth=0.6)
    ax.text(0.01, 0.97, f'({"ab"[scale == "206M"]}) {scale}', transform=ax.transAxes, fontsize=7.5, va='top')
    ax.grid(axis='y', color='#dddddd', linewidth=0.4); ax.set_axisbelow(True)
axs[1].set_xticks(x)
axs[1].set_xticklabels([f'{lab}\n({stats["jsd"][k]:.3f})' for k, lab in SETS])
axs[1].set_xlabel('Test set (unigram JSD to training data)')
axs[0].legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=7, ncol=3, handlelength=1.2, columnspacing=0.8)
fig.tight_layout(pad=0.3, h_pad=0.4, rect=(0.04, 0, 1, 1))
fig.text(0.01, 0.55, 'Perplexity change vs. dense (%)', rotation=90, va='center', ha='left')
fig.savefig(f'{OUT}/fig_transfer.pdf'); fig.savefig(f'{OUT}/fig_transfer.png', dpi=300)
plt.close(fig)

# ---------- Figure 2: training dynamics (a) 12M per epoch, (b) 206M validation ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.45, 1.75))
for v in VARS:
    curves = np.array([[math.exp(z) for z in log(v, 10200, s)['eval_nll']['val']] for s in SEEDS])
    ep = np.arange(1, curves.shape[1] + 1)
    a1.plot(ep, curves.mean(0), color=COL[v], linewidth=1.2, label=v,
            linestyle='--' if v == 'M4' else '-')
a1.set_xlabel('Epoch'); a1.set_ylabel('Validation perplexity'); a1.set_title('(a) 12M', fontsize=8)
a1.set_ylim(top=80); a1.legend(fontsize=6.5, loc='upper right')
spe = 1275  # steps per epoch
for v in VARS:
    logs = [json.load(open(f'medium_runs/{v}_seed{s}/log.json')) for s in SEEDS]
    curves = np.array([[math.exp(min(z, 20)) for z in g['val_loss']] for g in logs])
    a2.plot(np.array(logs[0]['val_steps']) / spe, curves.mean(0), color=COL[v],
            linewidth=1.0, linestyle='--' if v == 'M4' else '-')
a2.set_xlabel('Epoch'); a2.set_title('(b) 206M', fontsize=8)
a2.set_ylim(30, 55)
for a in (a1, a2):
    a.set_xticks([1, 5, 10, 15])
for a in (a1, a2):
    a.grid(color='#eeeeee', linewidth=0.4); a.set_axisbelow(True)
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(f'{OUT}/fig_curves.pdf'); fig.savefig(f'{OUT}/fig_curves.png', dpi=300)
plt.close(fig)

json.dump(stats, open(f'{OUT}/stats.json', 'w'), indent=1)
print(json.dumps({k: stats[k] for k in ['jsd', 'bootstrap']}, indent=1))
print({sc: {k: {kk: [round(x, 2) for x in vv] for kk, vv in v.items()} for k, v in d.items()} for sc, d in stats['rel_vs_dense'].items()})
