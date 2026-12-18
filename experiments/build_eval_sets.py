"""Build the evaluation sets.

  pubmed_clean   : 1000 complete PubMed articles (line begins with <abstract>, >=2 section tags,
                   fills the 512-token window)
  physics_clean  : physics test articles minus the 53 docs whose prefix occurs in train.pt
  arxiv_cs/math/physics_heldout : 1000 docs each from arXiv lines never used in train/val/test
                   (outside the 12k docs sampled by prepare_data), assigned to a field by keyword heuristic

Also reports which section tags are visible inside the 512-token window for every set.
"""
import collections, json, os, pickle, random, re, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from src.tokenizer import BPETokenizer  # noqa: E402

OUT = 'experiments/eval_data'
os.makedirs(OUT, exist_ok=True)
SEQ = 512
N = 1000
SECTION_TAGS = ('<abstract>', '<intro>', '<methods>', '<results>', '<conclusion>')

tk = pickle.load(open('tokenizer_sci.pkl', 'rb'))
tok = BPETokenizer(vocab=tk['vocab'], merges=tk['merges'])

CS = r'\b(algorithm|algorithms|neural|dataset|datasets|network|networks|learning|classifier|software|complexity|graph|graphs|protocol|server|query|queries|compiler|benchmark|accuracy|training)\b'
PH = r'\b(quantum|lattice|magnetic|galaxy|galaxies|stellar|spin|photon|electron|neutrino|hamiltonian|cosmological|thermal|plasma|phonon|boson|fermion|superconduct\w*|gauge|redshift|luminosity|black hole)\b'
MA = r'\b(theorem|lemma|proof|corollary|manifold|banach|hilbert|homolog\w*|algebra|algebras|polynomial|conjecture)\b'


def field(t):
    t = t.lower()[:6000]
    c = {k: len(re.findall(p, t)) for k, p in (('cs', CS), ('physics', PH), ('math', MA))}
    best = max(c, key=c.get)
    others = max(v for k, v in c.items() if k != best)
    return best if c[best] >= 5 and c[best] >= 2 * others else None  # strict: clearly dominant field


def encode(lines):
    ids, sec, cite, bound, hier = [], [], [], [], []
    for t in lines:
        e = tok.encode(t, max_length=SEQ, padding=True, return_structure=True)
        ids.append(torch.tensor(e['input_ids'], dtype=torch.long))
        sec.append(torch.tensor(e['section_ids'], dtype=torch.long))
        cite.append(torch.tensor(e['citation_distances'], dtype=torch.long))
        bound.append(torch.tensor(e['boundary_flags'], dtype=torch.float32))
        hier.append(torch.tensor(e['hierarchy_positions'], dtype=torch.float32))
    return {'input_ids': ids, 'structure_info': {'section_ids': sec, 'citation_distances': cite,
                                                  'boundary_flags': bound, 'hierarchy_positions': hier}}


def full_window(t):
    return len(tok.encode(t, max_length=None, padding=False, return_structure=False)['input_ids']) >= SEQ


def save(name, data, note):
    torch.save(data, f'{OUT}/{name}.pt')
    print(f'{name}: {len(data["input_ids"])} docs  ({note})')


def section_visibility(path):
    d = torch.load(path, weights_only=False)
    ids, sec = d['input_ids'], d['structure_info']['section_ids']
    names = {0: 'abstract', 1: 'intro', 3: 'methods', 5: 'results', 7: 'conclusion'}
    n_sec = collections.Counter(len(set(s[x != 0].tolist()) - {10}) for s, x in zip(sec, ids))
    tok_share = collections.Counter()
    tot = 0
    for s, x in zip(sec, ids):
        v = s[x != 0].tolist(); tot += len(v); tok_share.update(v)
    return {'docs_by_num_sections_in_window': dict(sorted(n_sec.items())),
            'token_share_by_section': {names.get(k, 'untagged'): round(v / tot, 4) for k, v in sorted(tok_share.items())},
            'mean_nonpad_tokens': sum(int((x != 0).sum()) for x in ids) / len(ids)}


def main():
    rng = random.Random(2026)

    # ---- PubMed clean: complete articles only
    pub = [l for l in open('data/pubmed_structured.txt', encoding='utf-8')
           if l.lstrip().startswith('<abstract>') and sum(tag in l for tag in SECTION_TAGS) >= 2 and len(l) > 4000]
    rng.shuffle(pub)
    keep = [l for l in pub[:3 * N] if full_window(l)][:N]
    save('pubmed_clean', encode(keep), f'from {len(pub)} complete-article lines')

    # ---- arXiv held-out (never sampled by prepare_data: it used the first 12k after shuffle(seed=42))
    arx = open('data/real_structured_corpus.txt', encoding='utf-8').readlines()
    random.seed(42); random.shuffle(arx)
    used = set(t.strip()[:300] for t in arx[:12000])
    pool = [t for t in arx[12000:] if t.strip()[:300] not in used and len(t) > 4000]
    rng.shuffle(pool)
    buckets = collections.defaultdict(list)
    for t in pool:
        f = field(t)
        if f and len(buckets[f]) < N and full_window(t):
            buckets[f].append(t)
        if all(len(buckets[k]) >= N for k in ('cs', 'math', 'physics')):
            break
    for f in ('cs', 'math', 'physics'):
        save(f'arxiv_{f}_heldout', encode(buckets[f]), 'unseen arXiv docs, keyword-assigned field')

    # ---- Physics decontaminated
    tr = torch.load('ablation_data/train.pt', weights_only=False)['input_ids']
    seen = set(tuple(x[:64].tolist()) for x in tr)
    ph = torch.load('ablation_data/physics_test.pt', weights_only=False)
    keep_idx = [i for i, x in enumerate(ph['input_ids']) if tuple(x[:64].tolist()) not in seen]
    ph_clean = {'input_ids': [ph['input_ids'][i] for i in keep_idx],
                'structure_info': {k: [v[i] for i in keep_idx] for k, v in ph['structure_info'].items()}}
    save('physics_clean', ph_clean, f'removed {len(ph["input_ids"]) - len(keep_idx)} train-overlapping docs')

    stats = {}
    for name, path in [('train', 'ablation_data/train.pt'), ('arxiv_test', 'ablation_data/test.pt'),
                       ('pubmed_source', 'ablation_data/pubmed_test.pt'), ('physics_source', 'ablation_data/physics_test.pt')] + \
                      [(n[:-3], f'{OUT}/{n}') for n in sorted(os.listdir(OUT)) if n.endswith('.pt')]:
        stats[name] = section_visibility(path)
        print(name, stats[name])
    json.dump(stats, open('experiments/results/eval_set_stats.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
