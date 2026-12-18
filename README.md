# Structure-Conditioned Sparse Attention (SSAA) for Scientific Documents

Code, evaluation scripts, result files and training logs for a controlled study of whether
conditioning learned sparse attention on document structure (sections, section boundaries and
citations) improves cross-domain language modeling of scientific text.

## Summary

Decoder-only language models that differ **only** in their attention are trained on the same arXiv
data (the first 512 tokens of 10,200 articles, about 5.2M tokens) at two sizes (12M and 206M
parameters, 3 seeds each) and tested on five sets at increasing distance from the training data.

| Variant | Attention |
|---|---|
| **M1 Dense** | Full causal attention |
| **M2 Fixed sparse** | Local window (the 64 preceding tokens) + 4 global tokens |
| **M3 Content sparse** | M2 + the 32 highest-scoring past tokens from a learned selector |
| **M4 SSAA** | M3 with the selector also conditioned on section, boundary and citation metadata |

**Findings**

1. **Learned content-based sparse attention gives the largest gain.** Relative to dense attention
   it lowers perplexity at both sizes by 3.7–4.0% in-domain and by 2.8–5.3% on held-out computer
   science, mathematics and PubMed text, for every seed and test set. Fixed sparse attention gives
   no consistent gain.
2. **Structure adds nothing on top of content.** At 206M, SSAA is equivalent to content-only
   selection within ±1% on all five test sets under document resampling (90% bootstrap CI; with
   seeds as the unit, the 90% t-interval is within ±3.4% and includes zero). Replacing its
   structural input with neutral or shuffled values changes perplexity by less than 0.05%.
3. **Two likely reasons:** the 512-token window holds little structure (96.8% of training
   tokens are abstract or introduction), and a linear probe finds section identity, mainly the
   abstract–introduction distinction, in every variant's hidden states without explicit metadata.
   The probe beats a position-only baseline by 12–22 points.

## Figures

| | |
|---|---|
| ![Architecture](figures/fig_arch.png) | ![Transfer](figures/fig_transfer.png) |
| **Fig. 1** Sparse attention in M2–M4. The union mask enters attention multiplicatively, so the selector receives gradients. | **Fig. 2** Perplexity change vs. dense attention at (a) 12M and (b) 206M (best checkpoint, mean ± s.d. over 3 seeds); test sets ordered by unigram JSD from training. |
| ![Structural parameters](figures/fig_params.png) | ![Training curves](figures/fig_curves.png) |
| **Fig. 3** Learned SSAA structural parameters per layer (12M; 3 seeds; dashed: initial value). | **Fig. 4** Validation perplexity (mean of 3 seeds): (a) 12M; (b) 206M, which overfits after about six epochs. |

All figures are generated from the files in this repository by `experiments/make_paper_figures.py`,
`make_arch_figure.py` and `make_struct_param_figure.py`.

## Results

Perplexity (PPL) is token-weighted over all non-padding tokens; every document is truncated to its
first 512 tokens and scored as one sequence. Values are mean ± s.d. over seeds 42, 123 and 7 at the
checkpoint with the lowest validation loss.

### 12M models

| Test set (JSD) | M1 Dense | M2 Fixed | M3 Content | M4 SSAA |
|---|---|---|---|---|
| arXiv test (0.019) | 48.26 ± 0.35 | 47.68 ± 0.32 | **46.31 ± 0.31** | 46.51 ± 0.45 |
| Physics (0.025) | 42.22 ± 0.28 | 41.73 ± 0.24 | **40.59 ± 0.20** | 40.74 ± 0.33 |
| CS held-out (0.076) | 69.08 ± 0.61 | 68.02 ± 0.44 | **66.25 ± 0.38** | 66.56 ± 0.50 |
| Math held-out (0.098) | 58.11 ± 0.32 | 57.24 ± 0.63 | **55.36 ± 0.39** | 55.74 ± 0.52 |
| PubMed (0.212) | 338.2 ± 6.6 | 343.6 ± 11.3 | **328.9 ± 4.8** | 330.1 ± 8.0 |

Every 12M run reaches its best validation loss in epoch 14 or 15.

### 206M models

| Test set | M1 Dense | M2 Fixed | M3 Content | M4 SSAA |
|---|---|---|---|---|
| arXiv test | 36.30 ± 0.32 | 36.86 ± 0.06 | **34.95 ± 0.48** | **34.95 ± 0.09** |
| Physics | 31.86 ± 0.25 | 32.31 ± 0.09 | 30.76 ± 0.33 | **30.74 ± 0.07** |
| CS held-out | 52.57 ± 0.48 | 53.39 ± 0.12 | **50.47 ± 0.89** | 50.57 ± 0.30 |
| Math held-out | 44.62 ± 0.45 | 45.43 ± 0.07 | **42.59 ± 0.93** | 42.80 ± 0.29 |
| PubMed | 268.7 ± 1.2 | 276.8 ± 2.2 | 254.5 ± 7.5 | **253.2 ± 4.2** |

All twelve 206M runs reach their lowest validation loss late in epoch 6 (step 7,600) and then
overfit the 10.2K training documents. At the final checkpoint, M3 is 5.4–8.6% and SSAA 5.1–8.0%
below dense attention, and M2 is 3.1–5.6% above it, with the same sign for every seed and test set.

### SSAA (M4) vs. content-only selection (M3)

PPL change of SSAA relative to M3 in % (positive: SSAA has higher PPL), paired document-level
bootstrap with 2,000 resamples averaged over the three seed pairs.

12M, three training-set sizes (95% CI):

| Training docs | arXiv test | PubMed |
|---|---|---|
| 10,200 | +0.44 [+0.30, +0.58] | +0.39 [+0.14, +0.62] |
| 5,100 | +0.38 [+0.24, +0.52] | +1.81 [+1.59, +2.03] |
| 2,550 | +0.50 [+0.38, +0.62] | +0.79 [+0.58, +0.99] |

206M (90% CI), and the PPL change of SSAA when its structural input is replaced by neutral values or
by another document's metadata:

| Test set | M4 vs. M3 [90% CI] | Neutral | Shuffled |
|---|---|---|---|
| arXiv | +0.02 [−0.13, +0.19] | +0.009 | −0.001 |
| Physics | −0.06 [−0.20, +0.09] | +0.011 | +0.001 |
| CS | +0.21 [+0.05, +0.37] | +0.006 | −0.003 |
| Math | +0.52 [+0.35, +0.68] | +0.001 | −0.002 |
| PubMed | −0.48 [−0.69, −0.27] | −0.002 | −0.002 |

At 12M the largest change from replacing the structural input is 0.2%. The learned structural
parameters agree: at 12M the citation weight γ grows from 0.3 to 0.43–1.03 and the first layer
learns a positive bias for abstract tokens (0.30–0.33); at 206M all structural parameters stay
close to their initial values (γ 0.22–0.44, β 0.49–0.54, |α| ≤ 0.12).

### Section probe

Accuracy (%) of a logistic-regression probe on frozen final-layer states (mean over 3 seeds and
5 probe runs):

| Variant | 12M arXiv | 12M PubMed | 206M arXiv | 206M PubMed |
|---|---|---|---|---|
| M1 Dense | 93.8 | 84.5 | 94.8 | 88.7 |
| M2 Fixed | 92.7 | 79.6 | 94.1 | 87.0 |
| M3 Content | 93.3 | 84.3 | 94.8 | 89.8 |
| M4 SSAA | 93.4 | 83.8 | 94.6 | 89.0 |
| Majority class | 50.3 | 63.3 | 50.3 | 63.3 |
| Position only | 79.6 | 67.6 | 79.6 | 67.6 |

The position-only baseline gives each position in the window its most frequent section among the
probe's training tokens (`experiments/position_baseline.py`, `experiments/results/position_baseline.json`).

## Data

Training data: 12,000 randomly sampled arXiv articles from the scientific-papers corpus of Cohan
et al. (2018), split 10,200 / 900 / 900. The corpus covers several fields (keyword check: about 62%
physics, 10% computer science, 6% mathematics, 23% unassigned).

| Set | Docs | Mean tokens | 2 sections (%) | Abstract + intro tokens (%) | JSD |
|---|---|---|---|---|---|
| Train | 10,200 | 508.5 | 87.7 | 96.8 | – |
| arXiv test | 900 | 508.9 | 88.7 | 97.0 | 0.019 |
| Physics (53 docs overlapping training removed) | 947 | 510.7 | 86.9 | 97.5 | 0.025 |
| CS held-out | 1,000 | 512.0 | 92.8 | 98.4 | 0.076 |
| Math held-out | 1,000 | 512.0 | 93.7 | 99.0 | 0.098 |
| PubMed (complete articles) | 1,000 | 512.0 | 81.7 | 92.2 | 0.212 |

Statistics are computed within the 512-token window (`experiments/results/eval_set_stats.json`).
Prefix matching on the first 64 tokens finds no other train/test overlap apart from two Physics
documents (`experiments/results/physics_clean_exclude.json`), which change perplexity by less than
0.1%.

## Model and training settings

| Setting | 12M | 206M |
|---|---|---|
| Hidden size / FFN width | 256 / 1,024 | 896 / 3,584 |
| Layers / query heads / KV heads | 4 / 4 / 2 | 14 / 14 / 7 |
| Parameters, M1 and M2 | 12.13M | 197.29M |
| Parameters, M3 / M4 | 12.32M / 12.32M | 205.73M / 205.73M |
| Context / window / global tokens / k | 512 / 128 / 4 / 32 | 512 / 128 / 4 / 32 |
| Batch / epochs / steps | 8 / 15 / 19,125 | 8 / 15 / 19,125 |
| Optimizer | AdamW, lr 1e-4, weight decay 0.01 | same |
| Warmup steps (then cosine decay) | 500 | 300 |
| Dropout / gradient clipping | 0.1 / 1.0 | 0.1 / 1.0 |
| Precision | fp32 | fp32, activation checkpointing |
| Seeds | 42, 123, 7 | 42, 123, 7 |

Backbone: RMSNorm, SwiGLU, grouped-query attention, rotary embeddings, tied embeddings, 32K BPE
vocabulary with ten special tokens (`<pad>`, `<unk>`, `<bos>`, `<eos>`, `<abstract>`, `<intro>`,
`<methods>`, `<results>`, `<conclusion>`, `<cite>`). SSAA adds 134 parameters per layer to M3. The
top-k selection is trained with a straight-through estimator and the mask enters attention
multiplicatively. Masks are applied over full attention, so this implementation measures modeling
quality, not speed or memory.

## Repository structure

```
ablation_study.py                models M1-M4, data preparation, 12M training loop
src/tokenizer.py                 BPE tokenizer with structural tokens and metadata extraction
scripts/                         arXiv download and tokenizer training
experiments/
  train_tiny_transfer.py         12M runs, per-epoch evaluation on every test set (--n_train for data scaling)
  train_medium.py                206M runs (resumable; --ckpt for activation checkpointing)
  run_medium_queue.py            all twelve 206M runs
  build_eval_sets.py             held-out and cleaned test sets
  audit_data.py                  domain mix and train/test overlap check
  compute_jsd.py                 unigram JSD of each test set from the training data
  eval_medium.py                 206M test evaluation incl. neutral / shuffled structure controls
  eval_tiny_controls.py          12M structure controls
  section_probe.py               probe utilities; section_probe_12m.py / section_probe_medium.py run it
  position_baseline.py           position-only baseline for the section probe
  run_medium_eval.py             206M evaluation followed by the probe
  struct_params_medium.py        learned structural parameters of the 206M SSAA models
  analyze_medium.py              206M bootstrap statistics, equivalence tests and summary
  make_paper_figures.py          Figs. 2 and 4 and 12M statistics (figures/stats.json)
  make_arch_figure.py            Fig. 1
  make_struct_param_figure.py    Fig. 3 and 12M structural parameters
  results/                       all evaluation outputs (JSON)
  tiny_runs/*/log.json           per-epoch logs of all 24 12M runs
medium_runs/*/log.json           training logs of all 12 206M runs
figures/                         Figs. 1-4 (PDF and PNG) and figure statistics
```

## Reproducing

```bash
pip install -r requirements.txt   # Python 3.10+, PyTorch 2.x
```

**1. Data.** Download the arXiv and PubMed parts of the
[scientific_papers dataset](https://huggingface.co/datasets/armanc/scientific_papers) (Cohan et al., 2018):

```bash
python -c "import gdown; gdown.download('https://drive.google.com/uc?id=1b3rmCSIoh6VhD4HKWjI4HOW-cSwcwbeC', 'data/arxiv_papers.tar.gz', quiet=False)"
python -c "import zipfile; zipfile.ZipFile('data/arxiv_papers.tar.gz').extractall('data/arxiv_raw')"
python -c "import gdown; gdown.download('https://drive.google.com/uc?id=1lvsqvsFi3W-pE1SqNZI0s8NR9rC1tsja', 'data/pubmed_papers.tar.gz', quiet=False)"
python -c "import zipfile; zipfile.ZipFile('data/pubmed_papers.tar.gz').extractall('data/pubmed_raw')"
```

**2. Structured corpus, tokenizer and training data.** Build `data/real_structured_corpus.txt`
(section headings mapped to `<abstract>`, `<intro>`, `<methods>`, `<results>`, `<conclusion>`;
citations to `<cite>`), then:

```bash
python scripts/train_tokenizer.py --corpus data/real_structured_corpus.txt --vocab_size 32000 --output tokenizer_sci.pkl
python ablation_study.py prepare --corpus data/real_structured_corpus.txt --tokenizer tokenizer_sci.pkl
python experiments/build_eval_sets.py
python experiments/compute_jsd.py
```

**3. 12M experiments:**

```bash
for s in 42 123 7; do for v in M1 M2 M3 M4; do
  python experiments/train_tiny_transfer.py --variant $v --seed $s; done; done
for n in 2550 5100; do for s in 42 123 7; do for v in M3 M4; do
  python experiments/train_tiny_transfer.py --variant $v --seed $s --n_train $n; done; done; done
python experiments/eval_tiny_controls.py
python experiments/section_probe_12m.py
python experiments/position_baseline.py
```

**4. 206M experiments:**

```bash
python experiments/run_medium_queue.py          # M1-M4 x seeds 42, 123, 7
python experiments/run_medium_eval.py           # test evaluation, structure controls, section probe
python experiments/struct_params_medium.py
python experiments/analyze_medium.py
```

**5. Figures:**

```bash
python experiments/make_paper_figures.py
python experiments/make_arch_figure.py
python experiments/make_struct_param_figure.py
```

**Compute** (single NVIDIA RTX 4060, 8 GB; wall-clock per run): 12M, about 37 min (M1), 39 min (M2),
48 min (M3) and 123 min (M4); 206M, 8.7–8.8 h (M1), 9.3 h (M2), 11.2 h (M3) and 15.8 h (M4).

Large files (corpus, tokenized data, evaluation tensors, checkpoints) are not in the repository.

## License

MIT
