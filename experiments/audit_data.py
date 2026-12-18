"""Check the data splits: reproduce prepare_data() split, estimate domain mix, check train/test overlap,
and count how many PubMed lines are complete articles (start with <abstract>)."""
import random, re, json, collections, sys
src = 'data/real_structured_corpus.txt'
texts = open(src, encoding='utf-8').readlines()
random.seed(42); random.shuffle(texts)
texts = texts[:12000]
n_tr, n_va = int(len(texts)*0.85), int(len(texts)*0.075)
train, val, test = texts[:n_tr], texts[n_tr:n_tr+n_va], texts[n_tr+n_va:]
print('split', len(train), len(val), len(test))

CS = r'\b(algorithm|algorithms|neural|dataset|datasets|network|networks|learning|classifier|software|computational complexity|graph|graphs|protocol|server|query|queries|compiler|benchmark|accuracy|training)\b'
PH = r'\b(quantum|lattice|magnetic|galaxy|galaxies|stellar|spin|photon|electron|neutrino|hamiltonian|cosmological|thermal|plasma|phonon|boson|fermion|superconduct\w*|gauge|redshift|luminosity|black hole)\b'
MA = r'\b(theorem|lemma|proof|corollary|manifold|banach|hilbert|homolog\w*|algebra|algebras|polynomial|conjecture)\b'
def dom(t):
    t = t.lower()[:6000]
    c = {k: len(re.findall(p, t)) for k, p in (('cs', CS), ('physics', PH), ('math', MA))}
    return max(c, key=c.get) if max(c.values()) >= 3 else 'unclear'
mix = collections.Counter(dom(t) for t in train)
print('train domain mix (keyword heuristic):', {k: f'{v/len(train):.1%}' for k, v in mix.most_common()})

phys = open('data/physics_structured.txt', encoding='utf-8').readlines()
pmix = collections.Counter(dom(t) for t in phys[:1000])
print('physics_structured first 1000 mix:', {k: f'{v/1000:.1%}' for k, v in pmix.most_common()})
key = lambda t: t.strip()[:300]
trk = set(key(t) for t in train)
print('physics_structured lines (all 5000) also in TRAIN split:', sum(key(t) in trk for t in phys))
allk = set(key(t) for t in open(src, encoding='utf-8'))
print('physics_structured lines found anywhere in full training corpus:', sum(key(t) in allk for t in phys))
print('arXiv test docs also in train:', sum(key(t) in trk for t in test))

pub = open('data/pubmed_structured.txt', encoding='utf-8').readlines()
L = [len(l) for l in pub]
print('pubmed lines', len(pub), 'starting with <abstract>:', sum(l.lstrip().startswith('<abstract>') for l in pub),
      '| <100 chars:', sum(x < 100 for x in L))
