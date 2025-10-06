
from sklearn.manifold import TSNE
import torch 
import numpy as np
import bokeh.plotting as bp

from bokeh.plotting import save
from bokeh.models import HoverTool
import matplotlib.pyplot as plt 
import matplotlib 
import re, unicodedata
from functools import lru_cache
from pathlib import Path

tiny = 1e-6

WORD = re.compile(r"^[a-zA-ZÀ-ÿ_]+$")

def fold(s: str) -> str:
    s = s.lower()
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))

def load_stop(paths) -> set[str]:
    stop = set()
    for p in map(Path, paths):
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if ln: stop.add(fold(ln))
    return stop

@lru_cache(maxsize=4)

def _get_nlp(lang: str):
    import spacy
    pkg = {"es":"es_core_news_md","en":"en_core_web_md","pt":"pt_core_news_md"}[lang]
    try:
        return spacy.load(pkg, exclude=["parser","ner","textcat"])
    except Exception:
        nlp = spacy.blank(lang)  # fallback si falta el modelo
        try:
            nlp.add_pipe("lemmatizer", config={"mode":"lookup"})
        except Exception:
            pass
        return nlp

def tokenize_spacy(text: str, lang: str, stop_set: set[str],
                   allowed_pos={"NOUN","ADJ", "VERBS"}, drop_ents={"PERSON","ORG","FAC"}) -> list[str]:
    nlp = _get_nlp(lang)
    doc = nlp(text)
    out = []
    for t in doc:
        if not t.is_alpha or t.is_stop:               # stopwords del modelo spaCy
            continue
        if t.pos_ not in allowed_pos:                 # solo NOUN/ADJ (puedes añadir VERB)
            continue
        if t.ent_type_ in drop_ents:                  # quita nombres propios/afiliaciones
            continue
        lem = fold(t.lemma_)
        if len(lem) > 2 and WORD.match(lem) and lem not in stop_set:
            out.append(lem)
    return out


def _reparameterize(mu, logvar, num_samples):
    """Applies the reparameterization trick to return samples from a given q"""
    std = torch.exp(0.5 * logvar) 
    bsz, zdim = logvar.size()
    eps = torch.randn(num_samples, bsz, zdim).to(mu.device)
    mu = mu.unsqueeze(0)
    std = std.unsqueeze(0)
    res = eps.mul_(std).add_(mu)
    return res

def _docsets_from_tokens(data):
    """
    Convierte cada doc en un set de ids (1D), robusto a formas raras de loadmat.
    """
    docsets = []
    for d in data:
        arr = np.asarray(d).ravel()           # SIEMPRE 1D; evita squeeze(axis=0)
        docsets.append(set(arr.tolist()))
    return docsets

'''
def get_document_frequency(data, wi, wj=None):
    if wj is None:
        D_wi = 0
        for l in range(len(data)):
            doc = data[l].squeeze(0)
            if len(doc) == 1: 
                continue
                #doc = [doc.squeeze()]
            else:
                doc = doc.squeeze()
            if wi in doc:
                D_wi += 1
        return D_wi
    D_wj = 0
    D_wi_wj = 0
    for l in range(len(data)):
        doc = data[l].squeeze(0)
        if len(doc) == 1: 
            doc = [doc.squeeze()]
        else:
            doc = doc.squeeze()
        if wj in doc:
            D_wj += 1
            if wi in doc:
                D_wi_wj += 1
    return D_wj, D_wi_wj 
'''
def get_topic_coherence(beta_t, train_tokens, vocab, topn=10, eps=1e-12):
    """
    beta_t: ndarray [K, V] para el time-slice t (o promedio temporal)
    train_tokens: lista de documentos (cada doc: 1D de ids)
    Devuelve (coherencia_media, total_pares)
    """
    K, V = beta_t.shape
    top_words = [np.argsort(beta_t[k])[-topn:][::-1] for k in range(K)]
    docsets = _docsets_from_tokens(train_tokens)
    D = len(docsets)

    coh_sum, pair_cnt = 0.0, 0
    # Coherencia tipo UMass (log ((D_wi,wj + eps)/(D_wj)))
    for k in range(K):
        tw = top_words[k]
        for i in range(1, len(tw)):
            wi = tw[i]
            for j in range(i):
                wj = tw[j]
                D_wj = sum((wj in ds) for ds in docsets)
                D_wij = sum((wi in ds) and (wj in ds) for ds in docsets)
                # +eps para evitar log(0); UMass suele ser negativo (menos negativo = mejor)
                coh_sum += np.log((D_wij + eps) / (D_wj + eps))
                pair_cnt += 1
    tc = coh_sum / max(1, pair_cnt)
    return tc, pair_cnt

def log_gaussian(z, mu=None, logvar=None):
    sz = z.size()
    d = z.size(2)
    bsz = z.size(1)
    if mu is None or logvar is None:
        mu = torch.zeros(bsz, d).to(z.device)
        logvar = torch.zeros(bsz, d).to(z.device)
    mu = mu.unsqueeze(0)
    logvar = logvar.unsqueeze(0)
    var = logvar.exp()
    log_density = ((z - mu)**2 / (var+tiny)).sum(2) # b
    log_det = logvar.sum(2) # b
    log_density = log_density + log_det + d*np.log(2*np.pi)
    return -0.5*log_density

def logsumexp(x, dim=0):
    d = torch.max(x, dim)[0]   
    if x.dim() == 1:
        return torch.log(torch.exp(x - d).sum(dim)) + d
    else:
        return torch.log(torch.exp(x - d.unsqueeze(dim).expand_as(x)).sum(dim) + tiny) + d

def flatten_docs(docs): #to get words and doc_indices
    words = [x for y in docs for x in y]
    doc_indices = [[j for _ in doc] for j, doc in enumerate(docs)]
    doc_indices = [x for y in doc_indices for x in y]
    return words, doc_indices
    
def onehot(data, min_length):
    return list(np.bincount(data, minlength=min_length))

def nearest_neighbors(word, embeddings, vocab, num_words):
    # Si la palabra no está en el vocab, no rompas
    if word not in vocab:
        return []

    index = vocab.index(word)

    # Obtén la matriz VxE como numpy, sin gradiente
    if hasattr(embeddings, "weight"):               # p.ej. nn.Linear
        M_t = embeddings.weight
    elif isinstance(embeddings, torch.Tensor):      # ya es tensor VxE
        M_t = embeddings
    else:                                           # numpy u otro
        M = np.asarray(embeddings)
        vec = M[index]
        norms = np.linalg.norm(M, axis=1) + 1e-12
        vnorm = np.linalg.norm(vec) + 1e-12
        sims = (M @ vec) / (norms * vnorm)
        sims[index] = -1.0  # evita devolverte a ti mismo
        top_idx = np.argsort(-sims)[:num_words]
        return [vocab[i] for i in top_idx]

    # Entra aquí si era torch.* → quita gradiente y pásalo a numpy
    M = M_t.detach().cpu().numpy()
    vec = M[index]
    norms = np.linalg.norm(M, axis=1) + 1e-12
    vnorm = np.linalg.norm(vec) + 1e-12
    sims = (M @ vec) / (norms * vnorm)
    sims[index] = -1.0
    top_idx = np.argsort(-sims)[:num_words]
    return [vocab[i] for i in top_idx]

def visualize(docs, _lda_keys, topics, theta):
    tsne_model = TSNE(n_components=2, verbose=1, random_state=0, angle=.99, init='pca')
    # project to 2D
    tsne_lda = tsne_model.fit_transform(theta)
    colormap = []
    for name, hex in matplotlib.colors.cnames.items():
        colormap.append(hex)

    colormap = colormap[:len(theta[0, :])]
    colormap = np.array(colormap)

    title = '20 newsgroups TE embedding V viz'
    num_example = len(docs)

    plot_lda = bp.figure(plot_width=1400, plot_height=1100,
                     title=title,
                     tools="pan,wheel_zoom,box_zoom,reset,hover,previewsave",
                     x_axis_type=None, y_axis_type=None, min_border=1)

    plt.scatter(x=tsne_lda[:, 0], y=tsne_lda[:, 1],
                 color=colormap[_lda_keys][:num_example])
    plt.show()
