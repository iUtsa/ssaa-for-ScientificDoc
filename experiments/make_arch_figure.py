"""Architecture diagram of M2-M4 sparse attention ($FIG_OUT/fig_arch.pdf, default figures). Mirrors ablation_study.py
(SSAAFullAttention)."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, os.environ.get('FIG_OUT', 'figures'))
plt.rcParams.update({'font.family': 'serif', 'font.size': 7, 'mathtext.fontset': 'dejavuserif', 'pdf.fonttype': 42})

INK, MUTED = '#222222', '#555555'
FILL = {'neutral': '#f2f2f2', 'fixed': '#dbe9fb', 'learn': '#fde3d4', 'struct': '#d6f3ec', 'out': '#fff1c9'}
EDGE = {'neutral': '#888888', 'fixed': '#257de0', 'learn': '#f47230', 'struct': '#00a888', 'out': '#c99400'}

fig, ax = plt.subplots(figsize=(3.45, 2.3))
ax.set_xlim(0, 100); ax.set_ylim(0, 80); ax.axis('off')


def box(x, y, w, h, kind, title, sub=None, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.5', fc=FILL[kind], ec=EDGE[kind],
                                lw=0.8, ls=(0, (3, 2)) if dashed else '-'))
    if sub is None:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', color=INK, fontsize=6.6, fontweight='bold')
    else:
        ax.text(x + w / 2, y + h * 0.68, title, ha='center', va='center', color=INK, fontsize=6.6, fontweight='bold')
        ax.text(x + w / 2, y + h * 0.28, sub, ha='center', va='center', color=MUTED, fontsize=5.5)


def arrow(x1, y1, x2, y2, dashed=False, color=INK):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', lw=0.7, color=color, mutation_scale=6,
                                linestyle=(0, (3, 2)) if dashed else '-', shrinkA=0, shrinkB=0))


# row 1: inputs
box(8, 67, 44, 9, 'neutral', 'Hidden states', r'$\mathbf{h}_1,\dots,\mathbf{h}_n$')
box(60, 67, 39, 9, 'struct', 'Structure (M4 only)', 'section, boundary, citation', dashed=True)
# row 2: fixed components and selector
box(1, 47, 27, 10, 'fixed', 'Local window', '64 past tokens')
box(31, 47, 27, 10, 'fixed', 'Global tokens', 'first 4 tokens')
box(61, 47, 38, 10, 'learn', 'Selector score', r'importance $\times$ compatibility')
arrow(22, 66.4, 14.5, 57.6); arrow(30, 66.4, 44.5, 57.6); arrow(45, 66.4, 70, 57.6)
arrow(80, 66.4, 80, 57.6, dashed=True, color='#00a888')
# row 3: top-k
box(61, 30, 38, 10, 'learn', 'Top-$k$ past tokens', '$k=32$, straight-through')
arrow(80, 46.4, 80, 40.6)
# row 4: union mask, row 5: attention
box(8, 15, 84, 8, 'out', r'Union mask $m_{ij}\in\{0,1\}$')
arrow(14.5, 46.4, 30, 23.6); arrow(44.5, 46.4, 48, 23.6); arrow(80, 29.4, 70, 23.6)
box(8, 1, 84, 8, 'neutral', r'Causal attention $a_{ij}\propto m_{ij}\,e^{x_{ij}}$')
arrow(50, 14.4, 50, 9.6)

fig.savefig(os.path.join(OUT, 'fig_arch.pdf'), bbox_inches='tight', pad_inches=0.02)
fig.savefig(os.path.join(OUT, 'fig_arch.png'), dpi=300, bbox_inches='tight', pad_inches=0.02)
print('ok')
