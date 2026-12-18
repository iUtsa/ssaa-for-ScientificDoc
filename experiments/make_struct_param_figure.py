"""Learned SSAA structural parameters per layer (12M).

Reads the best checkpoints experiments/tiny_runs/M4_n10200_seed{42,123,7}/best.pt,
writes experiments/results/ssaa_struct_params.json and $FIG_OUT/fig_params.pdf/.png (default figures).
Initial values (ablation_study.py): alpha = 0, beta = 0.5, gamma = 0.3.
"""
import json, os
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
SEEDS = [42, 123, 7]
MARK = {42: 'o', 123: 's', 7: '^'}
LAYERS = [1, 2, 3, 4]
# section ids from src/tokenizer.py: abstract 0, intro 1, methods 3, results 5, conclusion 7, untagged 10
vals = {}
for s in SEEDS:
    ck = torch.load(f'experiments/tiny_runs/M4_n10200_seed{s}/best.pt', map_location='cpu', weights_only=False)
    sd = ck.get('model', ck.get('model_state_dict', ck))
    r = {k: [] for k in ['gamma', 'beta', 'alpha_abstract', 'alpha_intro']}
    for l in range(4):
        p = f'layers.{l}.attention.'
        r['gamma'].append(sd[p + 'citation_weight'].item())
        r['beta'].append(sd[p + 'boundary_bonus'].item())
        a = sd[p + 'section_importance']
        r['alpha_abstract'].append(a[0].item())
        r['alpha_intro'].append(a[1].item())
    vals[s] = r
json.dump(vals, open('experiments/results/ssaa_struct_params.json', 'w'), indent=1)

plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'legend.frameon': False, 'pdf.fonttype': 42})
GREEN, DARK, GREY = '#00b894', '#3a3a3a', '#9a9a9a'

fig, axs = plt.subplots(1, 3, figsize=(3.45, 1.6))
panels = [('gamma', 0.3, r'(a) Citation $\gamma$'), ('beta', 0.5, r'(b) Boundary $\beta$')]
for ax, (key, init, title) in zip(axs[:2], panels):
    ax.axhline(init, color=GREY, lw=0.8, ls='--')
    for s in SEEDS:
        ax.plot(LAYERS, vals[s][key], color=GREEN, lw=1.0, marker=MARK[s], ms=3.5)
    ax.set_title(title, fontsize=7.5)
    ax.set_xticks(LAYERS); ax.set_xlabel('Layer')
axs[0].text(4.1, 0.3, 'initial', color=GREY, fontsize=6.5, va='bottom', ha='right')
axs[1].set_ylim(0.3, 0.7)

ax = axs[2]
ax.axhline(0, color=GREY, lw=0.8, ls='--')
for s in SEEDS:
    ax.plot(LAYERS, vals[s]['alpha_abstract'], color=GREEN, lw=1.0, marker=MARK[s], ms=3.5)
    ax.plot(LAYERS, vals[s]['alpha_intro'], color=DARK, lw=1.0, marker=MARK[s], ms=3.5, ls=':')
ax.set_title(r'(c) Section $\alpha$', fontsize=7.5)
ax.set_xticks(LAYERS); ax.set_xlabel('Layer')
ax.text(1.3, 0.30, 'abstract', color=GREEN, fontsize=6.5, va='center')
ax.text(2.6, 0.17, 'intro', color=DARK, fontsize=6.5, va='center')
axs[0].set_ylabel('Learned value', labelpad=2)
fig.subplots_adjust(left=0.165, right=0.99, bottom=0.25, top=0.88, wspace=0.42)
OUT = os.environ.get('FIG_OUT', 'figures')
os.makedirs(OUT, exist_ok=True)
fig.savefig(f'{OUT}/fig_params.pdf'); fig.savefig(f'{OUT}/fig_params.png', dpi=300)
print(json.dumps(vals, indent=1))
