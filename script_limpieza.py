#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Prepara insumos para D-ETM:
 - stopwords (multilingüe + custom) y limpieza con spaCy (lemmas + POS),
 - bigramas con gensim Phrases,
 - vocabulario + BoW por documento,
 - splits train/valid/test + timestamps discretos,
 - mitades H1/H2 para 'document completion' en test,
 - guardado en .mat: tokens, counts, timestamps (por split) + vocab.pkl + years.npy.

Requisitos:
  pip install -U spacy gensim scikit-learn scipy
  python -m spacy download es_core_news_md en_core_web_md pt_core_news_md
  (opcional) fastText LID si deseas detectar idioma por documento.

NOTA: No pasamos stop_words al CountVectorizer (ya filtramos con spaCy).
"""
from __future__ import annotations

import argparse
import json
import random
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.io import savemat
from sklearn.feature_extraction.text import CountVectorizer
from gensim.models.phrases import Phrases, Phraser

# ---- utilidades (usamos tu utils.py si está) --------------------------------
try:
    from utils import load_stop, tokenize_spacy
except Exception:
    # Fallback mínimo (por si utils.py aún no tiene esas funciones)
    import re
    from functools import lru_cache
    WORD = re.compile(r"^[a-zA-ZÀ-ÿ_]+$")
    def _fold(s: str) -> str:
        s = s.lower()
        return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    def load_stop(paths) -> set[str]:
        st = set()
        for p in map(Path, paths):
            if p.exists():
                for ln in p.read_text(encoding="utf-8").splitlines():
                    ln = ln.strip()
                    if ln:
                        st.add(_fold(ln))
        return st
    @lru_cache(maxsize=4)
    def _get_nlp(lang: str):
        import spacy
        pkg = {"es":"es_core_news_md","en":"en_core_web_md","pt":"pt_core_news_md"}[lang]
        try:
            return spacy.load(pkg, exclude=["parser","ner","textcat"])
        except Exception:
            nlp = spacy.blank(lang)
            try:
                nlp.add_pipe("lemmatizer", config={"mode":"lookup"})
            except Exception:
                pass
            return nlp
    def tokenize_spacy(text: str, lang: str, stop_set: set[str],
                       allowed_pos={"NOUN","ADJ"}, drop_ents={"PERSON","ORG","FAC"}) -> list[str]:
        nlp = _get_nlp(lang)
        doc = nlp(text)
        out = []
        for t in doc:
            if not t.is_alpha or t.is_stop:
                continue
            if t.pos_ not in allowed_pos:
                continue
            if t.ent_type_ in drop_ents:
                continue
            lem = _fold(t.lemma_)
            if len(lem) > 2 and WORD.match(lem) and lem not in stop_set:
                out.append(lem)
        return out

# -----------------------------------------------------------------------------

def set_seed(seed: int = 21):
    random.seed(seed)
    np.random.seed(seed)

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="CSV con columnas de texto/fecha.")
    ap.add_argument("--title_col", default="Title")
    ap.add_argument("--text_col", default="Abstract")
    ap.add_argument("--time_col", default="Year")

    ap.add_argument("--data_root", default="detm_data")
    ap.add_argument("--min_df", type=int, default=10)
    ap.add_argument("--max_df", type=float, default=0.5)

    ap.add_argument("--stops", default="preprocess/stop_all.txt")
    ap.add_argument("--stops_extra", default="preprocess/stop_custom.txt")

    ap.add_argument("--default_lang", default="es", choices=["es","en","pt"])
    ap.add_argument("--lid_model", default="", help="Ruta a lid.176.bin (opcional)")

    ap.add_argument("--phr_min_count", type=int, default=10)
    ap.add_argument("--phr_threshold", type=float, default=10.0)

    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--test_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=21)
    return ap.parse_args()

def read_corpus(csv_path: Path, title_col: str, text_col: str, time_col: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if time_col not in df.columns:
        # Intentar columnas equivalentes
        cand = [c for c in df.columns if c.lower() in {"year","anio","año"}]
        if cand:
            time_col = cand[0]
        else:
            raise ValueError(f"No encuentro columna de año/tiempo: {time_col}")
    df[title_col] = df[title_col].fillna("").astype(str)
    df[text_col]  = df[text_col].fillna("").astype(str)
    df["combined"] = (df[title_col] + " " + df[text_col]).str.strip()
    # Normaliza a int si viene como string-fecha
    years = df[time_col]
    if not np.issubdtype(years.dtype, np.number):
        years = pd.to_datetime(years, errors="coerce").dt.year
    df["year"] = years.astype(int)
    return df[["year","combined"]]

def maybe_lid_predict(lid_model_path: str, texts: list[str], default_lang: str) -> list[str]:
    if not lid_model_path:
        return [default_lang] * len(texts)
    try:
        import fasttext
        lid = fasttext.load_model(lid_model_path)
        langs = []
        for t in texts:
            lab, prob = lid.predict(t.replace("\n"," ")[:5000])
            iso = lab[0].replace("__label__","")
            langs.append(iso if iso in {"es","en","pt"} else default_lang)
        return langs
    except Exception as e:
        print(f"[lid] aviso: no se pudo cargar/usar fastText ({e}). Se usa default_lang={default_lang}.")
        return [default_lang] * len(texts)

def build_bigrams(tokens_list: list[list[str]], min_count=10, threshold=10.0) -> list[list[str]]:
    phrases = Phrases(tokens_list, min_count=min_count, threshold=threshold)
    bigram = Phraser(phrases)
    return [bigram[toks] for toks in tokens_list]

def to_tokens_counts(csr: csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """
    Convierte una matriz CSR (docs×vocab) a arrays objeto:
    - tokens[i] = np.array([w1, w2, ...], dtype=int32)
    - counts[i] = np.array([c1, c2, ...], dtype=int32)
    """
    indptr, indices, data = csr.indptr, csr.indices, csr.data
    n_docs = csr.shape[0]
    toks = np.empty(n_docs, dtype=object)
    cts  = np.empty(n_docs, dtype=object)
    for i in range(n_docs):
        s, e = indptr[i], indptr[i+1]
        toks[i] = indices[s:e].astype(np.int32)
        cts[i]  = data[s:e].astype(np.int32)
    return toks, cts

def split_doc_completion(doc_tokens: np.ndarray, doc_counts: np.ndarray, vocab_size: int, rng: np.random.Generator):
    """
    Divide los tokens de un doc en dos mitades H1/H2 (50/50) a nivel de *palabra*,
    re-agrupa a BoW y devuelve (tok1, cnt1, tok2, cnt2).
    """
    if doc_tokens.size == 0:
        return np.array([], np.int32), np.array([], np.int32), np.array([], np.int32), np.array([], np.int32)

    # Expandir multiset de palabras según frecuencia
    words = np.repeat(doc_tokens, doc_counts)
    if words.size <= 1:
        # todo a H1 si hay 1 o 0
        binc = np.bincount(words, minlength=vocab_size)
        idx = np.nonzero(binc)[0].astype(np.int32)
        cnt = binc[idx].astype(np.int32)
        return idx, cnt, np.array([], np.int32), np.array([], np.int32)

    rng.shuffle(words)
    mid = words.size // 2
    w1, w2 = words[:mid], words[mid:]

    b1 = np.bincount(w1, minlength=vocab_size)
    b2 = np.bincount(w2, minlength=vocab_size)
    t1 = np.nonzero(b1)[0].astype(np.int32); c1 = b1[t1].astype(np.int32)
    t2 = np.nonzero(b2)[0].astype(np.int32); c2 = b2[t2].astype(np.int32)
    return t1, c1, t2, c2

def save_mat_tokens_counts(path: Path, name: str, tokens: np.ndarray, counts: np.ndarray, timestamps: np.ndarray | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    savemat(str(path / f"{name}_tokens.mat"), {"tokens": tokens}, do_compression=True)
    savemat(str(path / f"{name}_counts.mat"), {"counts": counts}, do_compression=True)
    if timestamps is not None:
        savemat(str(path / f"{name}_timestamps.mat"), {"timestamps": timestamps.astype(np.int32)}, do_compression=True)

# --- SALIDAS EXTRA: DTM (mult/seq) + vocab/timestamps/docs --------------------
from scipy.io import savemat
import pickle

def _write_vocab_txt_mat(vocab, out_dir: Path):
    # vocab.txt
    (out_dir / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    # vocab.mat (cellstr)
    savemat(str(out_dir / "vocab.mat"), {"vocab": np.array(vocab, dtype=object)}, do_compression=True)

def _write_timestamps_all(times_all: np.ndarray, out_dir: Path):
    # timestamps.mat (todos los docs, orden original)
    savemat(str(out_dir / "timestamps.mat"), {"timestamps": times_all.astype(np.int32)}, do_compression=True)
    # timestamps.pkl
    with open(out_dir / "timestamps.pkl", "wb") as f:
        pickle.dump(times_all.astype(np.int32), f)
    # timestamps.txt (una por línea)
    (out_dir / "timestamps.txt").write_text("\n".join(map(str, times_all.tolist())) + "\n", encoding="utf-8")

def _write_docs_processed(tokens_all: list[list[str]], out_dir: Path):
    # una línea por documento con tokens ya limpios/lemmas (orden original)
    lines = [" ".join(toks) for toks in tokens_all]
    (out_dir / "docs_processed.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

def _to_mult_lines(tokens_obj: np.ndarray, counts_obj: np.ndarray):
    """Genera líneas 'U idx:cnt ...' para el mult.dat."""
    for tk, ct in zip(tokens_obj, counts_obj):
        if len(tk) == 0:
            yield "0"
            continue
        # asegura orden creciente por índice
        order = np.argsort(tk, kind="mergesort")
        tk_s = tk[order].astype(int)
        ct_s = ct[order].astype(int)
        pairs = " ".join(f"{i}:{c}" for i, c in zip(tk_s, ct_s))
        yield f"{len(tk_s)} {pairs}"

def _write_dtm_files(prefix: str, out_dir: Path,
                     tokens_obj: np.ndarray, counts_obj: np.ndarray,
                     times: np.ndarray, n_times: int):
    """
    Escribe:
      - {prefix}-mult.dat   (docs en orden cronológico)
      - {prefix}-seq.dat    (conteo de docs por slice; primera línea n_times)
    """
    # reordenar por timestamp (estable)
    order = np.argsort(times, kind="mergesort")
    t_sorted = times[order]
    tok_sorted = tokens_obj[order]
    cnt_sorted = counts_obj[order]

    # seq.dat
    seq_counts = np.bincount(t_sorted, minlength=n_times)
    seq_path = out_dir / f"{prefix}-seq.dat"
    with open(seq_path, "w", encoding="utf-8") as f:
        f.write(str(n_times) + "\n")
        for c in seq_counts.tolist():
            f.write(str(int(c)) + "\n")

    # mult.dat
    mult_path = out_dir / f"{prefix}-mult.dat"
    with open(mult_path, "w", encoding="utf-8") as f:
        for line in _to_mult_lines(tok_sorted, cnt_sorted):
            f.write(line + "\n")


def main():
    args = parse_args()
    set_seed(args.seed)

    csv_path = Path(args.csv)
    out_dir  = Path(args.data_root) / f"min_df_{args.min_df}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[info] leyendo CSV: {csv_path}")
    df = read_corpus(csv_path, args.title_col, args.text_col, args.time_col)

    print("[info] cargando stopwords…")
    stop = load_stop([args.stops, args.stops_extra])

    print("[info] detección de idioma (opcional)…")
    langs = maybe_lid_predict(args.lid_model, df["combined"].tolist(), args.default_lang)

    print("[info] tokenizando con spaCy (lemmas+POS) …")
    tokens_list = [tokenize_spacy(txt, lang=lng, stop_set=stop) for txt, lng in zip(df["combined"].tolist(), langs)]

    # Elimina docs vacíos
    keep = [i for i,t in enumerate(tokens_list) if len(t) > 0]
    if len(keep) < len(tokens_list):
        df = df.iloc[keep].reset_index(drop=True)
        tokens_list = [tokens_list[i] for i in keep]

    print("[info] bigramas (gensim Phrases)…")
    tokens_list = build_bigrams(tokens_list, min_count=args.phr_min_count, threshold=args.phr_threshold)

    print("[info] vectorizando (CountVectorizer sin stop_words; min_df/max_df)…")
    vec = CountVectorizer(
        tokenizer=lambda x: x, preprocessor=lambda x: x, lowercase=False,
        min_df=args.min_df, max_df=args.max_df
    )
    X = vec.fit_transform(tokens_list)  # CSR
    vocab = vec.get_feature_names_out().tolist()
    V = len(vocab)
    print(f"[info] vocab = {V} | docs = {X.shape[0]}")

    # --- tiempos → índices 0..T-1 y guardamos mapping
    years = df["year"].to_numpy()
    uniq_years = np.sort(np.unique(years))
    year2code = {y:i for i,y in enumerate(uniq_years)}
    times = np.array([year2code[y] for y in years], dtype=np.int32)
    np.save(out_dir / "years.npy", uniq_years)  # para ejes en plot

    # --- split train/valid/test
    n = X.shape[0]
    rng = np.random.default_rng(args.seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_test = int(round(n * args.test_ratio))
    n_val  = int(round(n * args.val_ratio))
    te_idx = idx[:n_test]
    va_idx = idx[n_test:n_test+n_val]
    tr_idx = idx[n_test+n_val:]

    X_tr, X_va, X_te = X[tr_idx], X[va_idx], X[te_idx]
    t_tr, t_va, t_te = times[tr_idx], times[va_idx], times[te_idx]

    # --- BoW → (tokens, counts) por split
    tr_tokens, tr_counts = to_tokens_counts(X_tr)
    va_tokens, va_counts = to_tokens_counts(X_va)
    te_tokens, te_counts = to_tokens_counts(X_te)

    # --- mitades H1/H2 para test (document completion)
    print("[info] generando mitades H1/H2 para test…")
    te_h1_tokens = np.empty(len(te_tokens), dtype=object)
    te_h1_counts = np.empty(len(te_counts), dtype=object)
    te_h2_tokens = np.empty(len(te_tokens), dtype=object)
    te_h2_counts = np.empty(len(te_counts), dtype=object)
    for i, (tk, ct) in enumerate(zip(te_tokens, te_counts)):
        t1, c1, t2, c2 = split_doc_completion(tk, ct, V, rng)
        te_h1_tokens[i], te_h1_counts[i] = t1, c1
        te_h2_tokens[i], te_h2_counts[i] = t2, c2

    # --- guardar vocab.pkl
    import pickle
    with open(out_dir / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    print("[ok] vocab.pkl")

    # --- guardar .mat de cada split
    print("[info] guardando .mat (train/valid/test)…")
    save_mat_tokens_counts(out_dir, "bow_tr", tr_tokens, tr_counts, timestamps=t_tr)
    save_mat_tokens_counts(out_dir, "bow_va", va_tokens, va_counts, timestamps=t_va)
    save_mat_tokens_counts(out_dir, "bow_ts", te_tokens, te_counts, timestamps=t_te)
    # mitades test
    savemat(str(out_dir / "bow_ts_h1_tokens.mat"), {"tokens": te_h1_tokens}, do_compression=True)
    savemat(str(out_dir / "bow_ts_h1_counts.mat"), {"counts": te_h1_counts}, do_compression=True)
    savemat(str(out_dir / "bow_ts_h2_tokens.mat"), {"tokens": te_h2_tokens}, do_compression=True)
    savemat(str(out_dir / "bow_ts_h2_counts.mat"), {"counts": te_h2_counts}, do_compression=True)
    
    # --- artefactos extra para compatibilidad / utilidades -------------------
    # 2.1) vocab en .txt y .mat
    _write_vocab_txt_mat(vocab, out_dir)

    # 2.2) timestamps (todos los docs en ORDEN ORIGINAL del DataFrame tras limpieza)
    # 'times' fue reordenado por split; aquí recomputamos en orden original:
    times_all = np.array([year2code[y] for y in df["year"].to_numpy()], dtype=np.int32)
    _write_timestamps_all(times_all, out_dir)

    # 2.3) docs procesados (tokens limpios en ORDEN ORIGINAL)
    # 'tokens_list' en este punto está en orden original (tras filtrar vacíos y aplicar bigramas)
    _write_docs_processed(tokens_list, out_dir)

    # 2.4) ficheros DTM (mult/seq) por split (y H1/H2 de test)
    n_times = len(uniq_years)
    _write_dtm_files("dtm_tr", out_dir, tr_tokens, tr_counts, t_tr, n_times)
    _write_dtm_files("dtm_va", out_dir, va_tokens, va_counts, t_va, n_times)
    _write_dtm_files("dtm_ts", out_dir, te_tokens, te_counts, t_te, n_times)

    # Para H1/H2: usamos mismo orden de tiempos que test
    _write_dtm_files("dtm_ts_h1", out_dir, te_h1_tokens, te_h1_counts, t_te, n_times)
    _write_dtm_files("dtm_ts_h2", out_dir, te_h2_tokens, te_h2_counts, t_te, n_times)

    # --- metadatos
    meta = {
        "n_docs": n,
        "vocab": V,
        "train_docs": int(X_tr.shape[0]),
        "valid_docs": int(X_va.shape[0]),
        "test_docs":  int(X_te.shape[0]),
        "val_ratio": args.val_ratio, "test_ratio": args.test_ratio,
        "years_min": int(uniq_years.min()), "years_max": int(uniq_years.max()),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("[listo] Insumos creados en", out_dir)
    print("       Archivos .mat: bow_tr/va/ts + ts_h1/h2 ; vocab.pkl ; years.npy")

if __name__ == "__main__":
    main()