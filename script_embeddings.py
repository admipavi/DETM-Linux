# ── 1 · IMPORTS ────────────────────────────────────────────────────
#from pathlib import Path
import pathlib
import argparse, io, os, re, string, multiprocessing, pickle
import pandas as pd
import numpy as np
from gensim.utils  import simple_preprocess
from gensim.models import Word2Vec
'''
# ── 2 · TOKENIZACIÓN ───────────────────────────────────────────────
def tok(text: str, keep_accents: bool = True) -> list[str]:
    # limpieza mínima; simple_preprocess hace lower y filtra tokens cortos
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)  # URLs
    text = re.sub(r"\S+@\S+", " ", text)                # emails
    text = re.sub(r"\d+", " ", text)                    # números
    # OJO: NO quitamos tildes; keep_accents=True -> deacc=False
    return simple_preprocess(text, deacc=not keep_accents, min_len=2)
    '''

def tok(text: str, keep_accents: bool = True, stop_set: set[str] | None = None) -> list[str]:
    import re
    from gensim.utils import simple_preprocess

    # Limpieza estándar
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\d+", " ", text)

    # 🔥 Quita boilerplate de licencias/editoriales (amplía si ves nuevos patrones)
    boilerplate = [
        r"creative\s+commons", r"open\s+access", r"distributed\s+under",
        r"\bcc[-\s]*by\b", r"attribution", r"reproduction", r"permits", r"unrestricted",
        r"\blicensee\b", r"licensed\s+under",
        r"\b(bmj|wiley|springer|elsevier|taylor\s*&\s*francis|mdpi|de\s*gruyter|verlag|gmbh|pte|iop)\b",
        r"\b(oxford|cambridge|basel|singapore|london)\b",
        r"\b(periodicals?|publisher|employer|behalf)\b",
    ]
    for pat in boilerplate:
        text = re.sub(pat, " ", text, flags=re.I)

    tokens = simple_preprocess(text, deacc=not keep_accents, min_len=2)

    # ⛔️ Banlist (empieza con licencias/editoriales; evita quitar palabras de tu dominio)
    BAN = {
        "commons","attribution","permits","unrestricted","credited","reproduction",
        "licensee","pte","verlag","gmbh","wiley","bmj","mdpi","springer","elsevier",
        "periodicals","sons","llc","inc","basel","singapore","oxford","iop",
        "abstract","section","online"  # y cualquier metapalabra estructural
    }
    tokens = [t for t in tokens if t not in BAN and not t.isdigit()]
    if stop_set:
        tokens = [t for t in tokens if t not in stop_set]
    return tokens


# ── 3 · ARGS ───────────────────────────────────────────────────────
def build_args():
    ap = argparse.ArgumentParser("Entrena Word2Vec y exporta en formato word2vec .txt")
    ap.add_argument("--csv", default="detm_data/docs_metadata.csv",
                    help="CSV con el corpus (Title/Abstract por defecto).")
    ap.add_argument("--title_col", default="Title", help="Columna de título.")
    ap.add_argument("--text_col",  default="Abstract", help="Columna de texto.")
    ap.add_argument("--out_txt",   default="embeddings/acl/custom_emb_300d.txt",
                    help="Ruta de salida .txt en formato word2vec.")
    ap.add_argument("--dim",       type=int, default=300, help="Dimensión del embedding.")
    ap.add_argument("--window",    type=int, default=10,  help="Tamaño de ventana.")
    ap.add_argument("--min_count", type=int, default=5,   help="Mínimo de frecuencia.")
    ap.add_argument("--epochs",    type=int, default=10,  help="Épocas de entrenamiento.")
    ap.add_argument("--seed",      type=int, default=2025,help="Semilla.")
    ap.add_argument("--sg",        type=int, default=1,   help="1=skip-gram, 0=CBOW.")
    ap.add_argument("--keep_accents", action="store_true",
                    help="Si se especifica, PRESERVA tildes (recomendado para coincidir con vocab DETM).")
    ap.add_argument("--vocab_pkl", default="detm_data/min_df_10/vocab.pkl",
                    help="(Opcional) vocab.pkl del DETM para medir cobertura.")
    ap.add_argument("--rho_out",   default="",    
                    help="(Opcional) .npy para guardar ρ alineado al vocab (V×E). Útil si --train_embeddings 0.")
    
    ap.add_argument("--stops", default="preprocess/stop_all.txt",
                help="Ruta a stopwords combinadas para filtrar tokens del Word2Vec.")

    return ap.parse_args()

# ── 4 · MAIN ───────────────────────────────────────────────────────
def main():
    args = build_args()
    #out_path = Path(args.out_txt)
    out_path = pathlib.Path(args.out_txt)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    #from pathlib import Path
    def _fold(s: str) -> str:
        import unicodedata
        s = s.lower()
        return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))

    def _load_stop_set(path):
        p = pathlib.Path(path)
        if not p.exists():
            return set()
        return {_fold(x.strip()) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()}

    # dentro de main():
    stop_set = _load_stop_set(args.stops)

    # y al final de tok(...), tras tu BAN:
    #tokens = [t for t in tokens if t not in stop_set]      
        
    # 4.1 Carga corpus
    df = pd.read_csv(args.csv, encoding="utf-8")
    if args.title_col not in df.columns or args.text_col not in df.columns:
        raise ValueError(f"No encuentro columnas '{args.title_col}' y/o '{args.text_col}' en {args.csv}")
    docs = (df[args.title_col].fillna("") + " " + df[args.text_col].fillna("")).tolist()

    # 4.2 Tokeniza (‼️ preservamos tildes para coincidir con vocab DETM)
    sentences = [tok(doc, keep_accents=args.keep_accents, stop_set=stop_set) for doc in docs]
 
    # 4.3 Entrena Word2Vec
    w2v = Word2Vec(
        sentences   = sentences,
        vector_size = args.dim,
        window      = args.window,
        min_count   = args.min_count,
        sg          = args.sg,
        workers     = multiprocessing.cpu_count(),
        epochs      = args.epochs,
        seed        = args.seed,
        sorted_vocab= 1
    )

    # 4.4 Exporta en formato word2vec txt (incluye header "N D")
    w2v.wv.save_word2vec_format(str(out_path), binary=False)
    print(f"✓ Embeddings guardados en: {out_path}  (dim={args.dim}, vocab={len(w2v.wv)})")

    # 4.5 (Opcional) Cobertura contra vocab.pkl del DETM
    if args.vocab_pkl and os.path.exists(args.vocab_pkl):
        vocab = pickle.load(open(args.vocab_pkl, "rb"))
        if isinstance(vocab, np.ndarray): vocab = vocab.tolist()
        vocab = [str(w) for w in vocab]
        E_vocab = set(w2v.wv.key_to_index.keys())
        inter   = len(set(vocab) & E_vocab)
        cov     = inter/len(vocab)*100 if vocab else 0.0
        print(f"Cobertura vs DETM vocab: {inter}/{len(vocab)}  ({cov:.2f}%)")
        # muestra OOV
        oov = sorted(list(set(vocab) - E_vocab))[:30]
        if oov:
            print("OOV (muestra hasta 30):", ", ".join(oov))

    # 4.6 (Opcional) Guardar ρ alineado (V×E) para usar como fijo
    if args.rho_out:
        if not args.vocab_pkl or not os.path.exists(args.vocab_pkl):
            raise ValueError("--rho_out requiere --vocab_pkl existente.")
        vocab = pickle.load(open(args.vocab_pkl, "rb"))
        if isinstance(vocab, np.ndarray): vocab = vocab.tolist()
        vocab = [str(w) for w in vocab]

        V = len(vocab)
        E = args.dim
        R = np.zeros((V, E), dtype=np.float32)

        # fallback: media
        all_vecs = np.vstack([w2v.wv[w] for w in w2v.wv.key_to_index.keys()])
        fallback = all_vecs.mean(axis=0).astype(np.float32)

        hit = 0
        for i, w in enumerate(vocab):
            if w in w2v.wv:
                R[i] = w2v.wv[w].astype(np.float32); hit += 1
            else:
                R[i] = fallback
        #out_rho = Path(args.rho_out)
        out_rho = pathlib.Path(args.rho_out)
        out_rho.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_rho, R)
        print(f"✓ ρ alineado guardado en: {out_rho}  shape={R.shape}  cobertura={hit}/{V} ({hit/V*100:.2f}%)")

if __name__ == "__main__":
    main()
