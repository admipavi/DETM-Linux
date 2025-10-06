"""
script_data_science.py
----------------------
Pipeline completo de pre‑procesado para DETM/ETM.

• Lee un CSV con columnas `doc_id`, `abstract` y `year`.
• Tokeniza, limpia, aplica filtros min_df / max_df.
• Divide en train / valid / test y genera: 
    – bow_*_tokens.mat
    – bow_*_counts.mat
    – bow_*_timestamps.mat
    – words_* / doc_indices_*  (opcional)
    – dtm_*‑mult.dat           (opcional para compatibilidad DTM C++)

Todos los archivos se guardan en:
    detm_data/min_df_<N>/

Ajustes clave:
    • Manejo de rutas con pathlib.
    • create directories with mkdir(parents=True, exist_ok=True).
    • Extensión .mat asegurada en savemat.
    • Path.resolve() en prints para depuración.

Requiere: pandas, numpy, scipy, nltk, scikit‑learn.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import nltk
import pickle
import statistics
from utils import load_stop, tokenize_spacy
from gensim.models.phrases import Phrases, Phraser  # bigramas :contentReference[oaicite:3]{index=3}
from sklearn.feature_extraction.text import CountVectorizer  # vectorizador :contentReference[oaicite:4]{index=4}


# descargar recursos si faltan ------------------------------------------------
for pkg in ("punkt", "stopwords"):
    try:
        nltk.data.find(f"tokenizers/{pkg}") if pkg == "punkt" else nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

LANG_MAP = {"es": "spanish", "en": "english", "spanish": "spanish", "english": "english"}

# ---------------------------------------------------------------------------
# 0. Utilidades --------------------------------------------------------------
# ---------------------------------------------------------------------------
'''
def tokenize(text: str, *, lang: str = "english", lemmatize: bool = True) -> list[str]:
    """Tokeniza y limpia una cadena."""
    stops = set(stopwords.words(lang))
    tokens = [t.lower() for t in word_tokenize(text) if t.isalpha()]
    if lemmatize:
        lem = WordNetLemmatizer()
        tokens = [lem.lemmatize(t) for t in tokens]
    return [t for t in tokens if t not in stops]
'''
# reemplaza tu tokenize
def tokenize(text, lang="spanish"):
    language = "spanish" if str(lang).lower().startswith("span") else "english"
    try:
        from nltk import word_tokenize
        tokens = [t.lower() for t in word_tokenize(text, language=language) if t.isalpha()]
        if not tokens:  # fallback si quedó vacío
            raise ValueError("empty after nltk")
        return tokens
    except Exception:
        import re
        # regex sencillo compatible con es/en; ajusta si quieres conservar números
        return re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,}", text.lower())


def split_document_completion(tokens: list[np.ndarray], counts: list[np.ndarray]):
    """Parte cada documento de *tokens*, *counts* en dos mitades aleatorias (h1, h2)."""
    rng = np.random.default_rng(42)
    tok_h1, cnt_h1, tok_h2, cnt_h2 = [], [], [], []
    for t_ids, cts in zip(tokens, counts):
        idx = np.arange(len(t_ids))
        rng.shuffle(idx)
        half = len(idx) // 2
        idx1, idx2 = idx[:half], idx[half:]
        tok_h1.append(t_ids[idx1])
        cnt_h1.append(cts[idx1])
        tok_h2.append(t_ids[idx2])
        cnt_h2.append(cts[idx2])
    return tok_h1, cnt_h1, tok_h2, cnt_h2


def write_dtm_dat(path: Path, bows: list[tuple[np.ndarray, np.ndarray]]):
    """Escribe el *.dat* estilo DTM‐C++."""
    with path.open("w", encoding="utf‑8") as f:
        for tok_ids, cnts in bows:
            parts = " ".join(f"{i+1}:{c}" for i, c in zip(tok_ids, cnts))  # 1‑based idx
            f.write(f"{len(tok_ids)} {parts}\n")


# ---------------------------------------------------------------------------
# 1. Argumentos CLI ----------------------------------------------------------
# ---------------------------------------------------------------------------
'''
parser = argparse.ArgumentParser(description="Pre‑procesado para DETM/ETM")
parser.add_argument("csv", type=Path, help="CSV con columnas ID, Abstract, Year")
parser.add_argument("--min_df", type=int, default=5)
parser.add_argument("--max_df", type=float, default=0.9)
parser.add_argument("--lang", default="english")
args = parser.parse_args()
parser.add_argument("--text_col", default="Abstract",
                    help="Abstract")
parser.add_argument("--time_col", default="Year",
                    help="Year")
'''
parser = argparse.ArgumentParser(description="Pre‑procesado para DETM/ETM con títulos y últimos 5 años")
parser.add_argument("csv", type=Path, help="Ruta al CSV de entrada con columnas ID, Title, Abstract, Year")
parser.add_argument("--text_col", default="Abstract", help="Nombre de la columna con el texto")
parser.add_argument("--title_col", default="Title", help="Nombre de la columna con el título")
parser.add_argument("--time_col", default="Year", help="Nombre de la columna con el año")
parser.add_argument("--min_df", type=int, default=5, help="Frecuencia mínima de documentos por término")
parser.add_argument("--max_df", type=float, default=0.9, help="Frecuencia máxima (proporción)")
parser.add_argument("--lang", default="english", help="Idioma para stop-words (en/spanish)")
args = parser.parse_args()
 
# Rutas ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "detm_data" / f"min_df_{args.min_df}"
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"👉 Guardando salidas en: {OUT_DIR.resolve()}")

# ---------------------------------------------------------------------------
# 2. Cargar y tokenizar ------------------------------------------------------
# ---------------------------------------------------------------------------
df = pd.read_csv(args.csv)
if args.text_col not in df.columns or args.title_col not in df.columns or args.time_col not in df.columns:
    raise SystemExit(f"Faltan columnas en CSV: {args.text_col}, {args.title_col} o {args.time_col}")
# Extraer año como entero
years = pd.to_numeric(df[args.time_col], errors="coerce").astype(int)
df["year_num"] = years
# Filtrar últimos 5 años distintos
K = 5
distinct_years = sorted(df["year_num"].dropna().unique())
if len(distinct_years) < K:
    print(f"⚠️  Solo hay {len(distinct_years)} años distintos; usaré todos.")
last_years = distinct_years[-K:]
df = df[df["year_num"].isin(last_years)].reset_index(drop=True)
year2slice = {y: i for i, y in enumerate(last_years)}
df["slice"] = df["year_num"].map(year2slice)
T = len(last_years)

# Mapear a slices 0..len(last5)-1
year2slice = {yr: i for i, yr in enumerate(last_years)}
df["slice"] = df["year_num"].map(year2slice)

print(f"Documentos tras filtro temporal (últimos 5 años): {len(df)}")

# Construir texto combinado
df["combined"] = df[args.title_col].astype(str) + " " + df[args.text_col].astype(str)

# # Tokenizar
STOP = load_stop(["preprocess/stop_all.txt", "preprocess/stop_custom.txt"])
DEFAULT_LANG = "es"  # cambia si tu corpus es mayormente EN/PT

df["tokens"] = df["combined"].apply(lambda txt: tokenize_spacy(txt, lang=DEFAULT_LANG, stop_set=STOP))
# === BIGRAMAS (PMI) ===
texts = df["tokens"].tolist()
phr = Phrases(texts, min_count=10, threshold=10.0)  # ajusta según corpus :contentReference[oaicite:5]{index=5}
bigram = Phraser(phr)
df["tokens"] = [bigram[tok] for tok in texts]

# === VECTORIZACIÓN (BoW) con stoplist + max_df ===
vectorizer = CountVectorizer(
    tokenizer=lambda x: x, preprocessor=lambda x: x, lowercase=False,
    min_df=args.min_df, max_df=args.max_df)
X = vectorizer.fit_transform(df["tokens"])
vocab = vectorizer.get_feature_names_out()
print(f"Vocabulario final: {len(vocab)} palabras")

'''
# Filtrar por min_df y max_df
from sklearn.feature_extraction.text import CountVectorizer
vec = CountVectorizer(tokenizer=lambda x: x, preprocessor=lambda x: x,
                        min_df=args.min_df, max_df=args.max_df, token_pattern=None)
#Para analizar n-gramas 
# vec = CountVectorizer(tokenizer=lambda x:x, preprocessor=lambda x:x,
#                   ngram_range=(1,2), min_df=args.min_df, max_df=args.max_df)

X = vec.fit_transform(df["tokens"])
vocab = vec.get_feature_names_out()

print(f"Vocabulario final: {len(vocab)} palabras")
 '''
#Guardar vocabulario -------------------------------------------------------

sio.savemat(OUT_DIR / "vocab.mat", {"vocab": vocab})

# guardar vocab.txt y vocab.pkl
with open(OUT_DIR / "vocab.txt", "w", encoding="utf-8") as f:
    for w in vocab:
        f.write(f"{w}\n")
with open(OUT_DIR / "vocab.pkl", "wb") as f:
    pickle.dump(vocab.tolist(), f)
# ---------------------------------------------------------------------------
# 4. Partición train / valid / test -----------------------------------------
# ---------------------------------------------------------------------------
# Dividir splits
    n = len(df)
    n_train = int(0.8 * n)
    n_valid = int(0.1 * n)
    train_df = df.iloc[:n_train]
    valid_df = df.iloc[n_train:n_train+n_valid]
    test_df = df.iloc[n_train+n_valid:]
    print(f"Split → train {len(train_df)}, valid {len(valid_df)}, test {len(test_df)}")

# ---------------------------------------------------------------------------
# 5. Función para pasar de matriz CSR a listas ------------------------------
# ---------------------------------------------------------------------------

def csr_to_lists(csr):
    tokens, counts = [], []
    csr = csr.tocsr()
    for d in range(csr.shape[0]):
        row = csr.indices[csr.indptr[d]: csr.indptr[d + 1]]
        cnt = csr.data[csr.indptr[d]: csr.indptr[d + 1]]
        tokens.append(row.astype(np.int32))
        counts.append(cnt.astype(np.int32))
    return tokens, counts


# Document‑level BoW ---------------------------------------------------------

bow_tr_tokens, bow_tr_counts = csr_to_lists(X[train_df.index])
bow_va_tokens, bow_va_counts = csr_to_lists(X[valid_df.index])
bow_ts_tokens, bow_ts_counts = csr_to_lists(X[test_df.index])

# Timestamps ----------------------------------------------------------------
base_year = pd.to_datetime(df[args.time_col]).dt.year.min()
make_times = lambda series: (series - base_year).astype(np.int32).to_numpy()

timestamps_tr = train_df["slice"].astype(np.int32).to_numpy()
timestamps_va = valid_df["slice"].astype(np.int32).to_numpy()
timestamps_ts = test_df["slice"].astype(np.int32).to_numpy()
T = int(df["slice"].max()) + 1
print(f"T (slices temporales): {T}")

# guardar timestamps.txt y timestamps.pkl
# tomamos T continuo desde 0
T = int((pd.to_datetime(df[args.time_col]).dt.year - base_year).max()) + 1
print(f"T (slices temporales): {T}")
# list of time bins
time_list = list(range(T))
with open(OUT_DIR / "timestamps.txt", "w", encoding="utf-8") as f:
    for t in time_list:
        f.write(f"{t}\n")
with open(OUT_DIR / "timestamps.pkl", "wb") as f:
    pickle.dump(time_list, f)

# guardar .mat de timestamps
sio.savemat(OUT_DIR / "timestamps.mat", {"time_list": np.array(time_list, dtype=np.int32)})

# ---------------------------------------------------------------------------
# 6. Guardar MAT‑files -------------------------------------------------------
# ---------------------------------------------------------------------------

print("💾 Guardando archivos .mat …")

mats = [
    ("bow_tr_tokens.mat", {"tokens": np.array(bow_tr_tokens, dtype=object)}),
    ("bow_tr_counts.mat", {"counts": np.array(bow_tr_counts, dtype=object)}),
    ("bow_tr_timestamps.mat", {"timestamps": timestamps_tr}),
    ("bow_va_tokens.mat", {"tokens": np.array(bow_va_tokens, dtype=object)}),
    ("bow_va_counts.mat", {"counts": np.array(bow_va_counts, dtype=object)}),
    ("bow_va_timestamps.mat", {"timestamps": timestamps_va}),
    ("bow_ts_tokens.mat", {"tokens": np.array(bow_ts_tokens, dtype=object)}),
    ("bow_ts_counts.mat", {"counts": np.array(bow_ts_counts, dtype=object)}),
    ("bow_ts_timestamps.mat", {"timestamps": timestamps_ts}),
]

for fname, payload in mats:
    tgt = OUT_DIR / fname
    sio.savemat(tgt, payload, do_compression=True)
    print(f"  ✓ {tgt.name}")

# ---------------------------------------------------------------------------
# 7. Opcional: document completion + .dat -----------------------------------
# ---------------------------------------------------------------------------
def split_doc_completion(tok_list, cnt_list):
    rng = np.random.default_rng(42)
    tok1, cnt1, tok2, cnt2 = [], [], [], []
    for t, c in zip(tok_list, cnt_list):
        idx = np.arange(len(t))
        rng.shuffle(idx)
        half = len(idx) // 2
        idx1, idx2 = idx[:half], idx[half:]
        tok1.append(t[idx1])
        cnt1.append(c[idx1])
        tok2.append(t[idx2])
        cnt2.append(c[idx2])
    return tok1, cnt1, tok2, cnt2

tok_h1, cnt_h1, tok_h2, cnt_h2 = split_doc_completion(bow_ts_tokens, bow_ts_counts)
# guardar h1/h2 .mat
for name, data in [
    ("bow_ts_h1_tokens.mat", {"tokens": np.array(tok_h1, dtype=object)}),
    ("bow_ts_h1_counts.mat", {"counts": np.array(cnt_h1, dtype=object)}),
    ("bow_ts_h2_tokens.mat", {"tokens": np.array(tok_h2, dtype=object)}),
    ("bow_ts_h2_counts.mat", {"counts": np.array(cnt_h2, dtype=object)})
]:
    sio.savemat(OUT_DIR / name, data, do_compression=True)

# DTM .dat (compatibilidad) --------------------------------------------------

def write_dtm(path: Path, bows):
    with path.open("w", encoding="utf‑8") as f:
        for tok_ids, cnts in bows:
            parts = " ".join(f"{i+1}:{c}" for i, c in zip(tok_ids, cnts))
            f.write(f"{len(tok_ids)} {parts}\n")

print("💾 Guardando archivos .dat …")
write_dtm_dat(OUT_DIR / "dtm_tr-mult.dat", list(zip(bow_tr_tokens, bow_tr_counts)))
write_dtm_dat(OUT_DIR / "dtm_va-mult.dat", list(zip(bow_va_tokens, bow_va_counts)))
write_dtm_dat(OUT_DIR / "dtm_ts-mult.dat", list(zip(bow_ts_tokens, bow_ts_counts)))
write_dtm(OUT_DIR / "dtm_ts_h1-mult.dat", zip(tok_h1, cnt_h1))
write_dtm(OUT_DIR / "dtm_ts_h2-mult.dat", zip(tok_h2, cnt_h2))

# .seq.dat
print("💾 Guardando archivos .seq.dat …")

def write_seq(path: Path, times: np.ndarray):
    counts = np.bincount(times, minlength=T)
    with path.open("w", encoding="utf-8") as f:
        f.write(f"{T} " + " ".join(map(str, counts)) + "\n")

write_seq(OUT_DIR / "dtm_tr-seq.dat", timestamps_tr)
write_seq(OUT_DIR / "dtm_va-seq.dat", timestamps_va)
write_seq(OUT_DIR / "dtm_ts-seq.dat", timestamps_ts)
write_seq(OUT_DIR / "dtm_ts_h1-seq.dat", timestamps_ts)
write_seq(OUT_DIR / "dtm_ts_h2-seq.dat", timestamps_ts)


print("✅ Data ready !!")

# ----------------------
# 10. Verificación de salidas
# ----------------------
# Verificación
print("📝 Verificando salidas...")
# Vocab
print(f"Tamaño de vocabulario cargado: {len(vocab)} palabras")
# Splits stats
for label, df_split in [("Train", train_df), ("Valid", valid_df), ("Test", test_df)]:
    lens = [len(tok) for tok in df_split["tokens"]]
    print(f"{label}: docs={len(df_split)}, avg_tokens={statistics.mean(lens):.1f}, median_tokens={statistics.median(lens)}")
# Temporal
dist = Counter(df["slice"])
print(f"Slices temporales (T) cargado: {len(last_years)}")
for i in range(len(last_years)):
    print(f"  slice {i}: {dist.get(i,0)} docs")
print("✅ Verificación completa.")