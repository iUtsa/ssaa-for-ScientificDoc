"""Summary statistics for the 206M models from medium_eval.json and section_probe_medium.json.

  * mean and sample s.d. (ddof=1) of test perplexity over 3 seeds, per variant / test set / checkpoint
  * paired document-level bootstrap (2,000 resamples, same procedure as the 12M study): relative
    perplexity change of B vs A, averaged over the 3 seed pairs, with 95% and 90% intervals
  * equivalence (TOST at alpha=0.05): M4 vs M3 counts as equivalent within +/-margin when the 90%
    interval lies inside [-margin, +margin]
  * M4 structure controls: change in perplexity when the structure input is neutralised or shuffled
  * section probe: mean accuracy / macro-F1 per variant

Output: experiments/results/medium_summary.json
"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
EV = json.load(open('experiments/results/medium_eval.json'))
SEEDS, VARS = [42, 123, 7], ['M1', 'M2', 'M3', 'M4']
SETS = ['arxiv_test', 'physics_clean', 'arxiv_cs_heldout', 'arxiv_math_heldout', 'pubmed_clean']
MARGINS = [1.0, 2.0]
rng = np.random.default_rng(0)
out = {'ppl': {}, 'bootstrap': {}, 'structure_controls': {}, 'probe': {}}

for ck in ('best', 'final'):
    for v in VARS:
        for k in SETS:
            x = [EV[f'{v}_seed{s}/{ck}'][k]['ppl'] for s in SEEDS]
            out['ppl'][f'{v}/{ck}/{k}'] = {'mean': float(np.mean(x)), 'sd': float(np.std(x, ddof=1)), 'per_seed': x}


def tot_nll(key, k):
    r = EV[key][k]
    return np.array(r['per_doc_nll']) * np.array(r['per_doc_ntok']), np.array(r['per_doc_ntok'])


def boot(a, b, ck, k, B=2000, a_suffix='', b_suffix=''):
    """Relative perplexity change of b vs a, in % (negative = b has lower perplexity)."""
    pairs = []
    for s in SEEDS:
        na, t = tot_nll(f'{a}_seed{s}/{ck}{a_suffix}', k)
        nb, _ = tot_nll(f'{b}_seed{s}/{ck}{b_suffix}', k)
        pairs.append((na, nb, t))
    point = [100 * (math.exp((nb - na).sum() / t.sum()) - 1) for na, nb, t in pairs]
    n = len(pairs[0][2]); bs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        bs.append(np.mean([100 * (math.exp((nb[i] - na[i]).sum() / t[i].sum()) - 1) for na, nb, t in pairs]))
    r = {'mean_pct': float(np.mean(point)), 'per_seed_pct': point,
         'ci95_pct': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
         'ci90_pct': [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]}
    r['equivalent_within'] = {str(m): bool(-m < r['ci90_pct'][0] and r['ci90_pct'][1] < m) for m in MARGINS}
    return r


for ck in ('best', 'final'):
    for a, b in [('M1', 'M2'), ('M1', 'M3'), ('M1', 'M4'), ('M2', 'M3'), ('M3', 'M4')]:
        for k in SETS:
            out['bootstrap'][f'{b}_vs_{a}/{ck}/{k}'] = boot(a, b, ck, k)
    for mode in ('neutral', 'shuffled'):
        for k in SETS:
            out['structure_controls'][f'M4_{mode}_vs_M4/{ck}/{k}'] = boot('M4', 'M4', ck, k, b_suffix=f'/{mode}')

pp = 'experiments/results/section_probe_medium.json'
if os.path.exists(pp):
    P = json.load(open(pp))
    for v in VARS:
        runs = [P[f'{v}_seed{s}'] for s in SEEDS if f'{v}_seed{s}' in P]
        for k in ('arxiv_test', 'pubmed_clean'):
            acc = [np.mean([r['acc'] for r in run[k]]) for run in runs]
            f1 = [np.mean([r['macro_f1'] for r in run[k]]) for run in runs]
            out['probe'][f'{v}/{k}'] = {'acc_mean': float(np.mean(acc)), 'acc_sd': float(np.std(acc, ddof=1)) if len(acc) > 1 else None,
                                        'f1_mean': float(np.mean(f1)), 'n_seeds': len(runs),
                                        'majority': runs[0]['majority_baseline'][k] if runs else None}

json.dump(out, open('experiments/results/medium_summary.json', 'w'), indent=1)

# compact printout
for ck in ('best', 'final'):
    print(f'\n== test perplexity, {ck} checkpoint (mean +/- sd over 3 seeds) ==')
    print('      ' + ''.join(f'{k[:14]:>18}' for k in SETS))
    for v in VARS:
        print(f'{v:6}' + ''.join(f"{out['ppl'][f'{v}/{ck}/{k}']['mean']:>11.2f} +/-{out['ppl'][f'{v}/{ck}/{k}']['sd']:4.2f}" for k in SETS))
    print(f'-- paired bootstrap, % change (95% CI) --')
    for key, r in out['bootstrap'].items():
        if f'/{ck}/' in key:
            print(f"{key:40} {r['mean_pct']:+6.2f}  [{r['ci95_pct'][0]:+6.2f}, {r['ci95_pct'][1]:+6.2f}]  90%[{r['ci90_pct'][0]:+5.2f},{r['ci90_pct'][1]:+5.2f}] eq{r['equivalent_within']}")
    for key, r in out['structure_controls'].items():
        if f'/{ck}/' in key:
            print(f"{key:40} {r['mean_pct']:+6.3f}  [{r['ci95_pct'][0]:+6.3f}, {r['ci95_pct'][1]:+6.3f}]")
if out['probe']:
    print('\n== probe accuracy ==')
    for key, r in out['probe'].items():
        print(key, round(r['acc_mean'], 4), r['acc_sd'] and round(r['acc_sd'], 4), 'F1', round(r['f1_mean'], 4), 'maj', r['majority'] and round(r['majority'], 3))
