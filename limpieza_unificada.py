#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script unificado para preparar insumos de D‑ETM/ETM a partir de un CSV.

Incluye (todo parametrizable por CLI):
  • Limpieza con spaCy (lemmas, filtro por POS), stopwords custom y multilingüe.
  • Detección de idioma opcional vía fastText LID (lid.176.bin).
  • Bigramas con gensim Phrases/Phraser.
  • Vectorización con CountVectorizer (min_df/max_df) sobre tokens pre‑limpios.
  • Partición train/valid/test.
  • Conversión a .mat (tokens, counts, timestamps) para cada split.
  • Document completion (H1/H2) para test.
  • Artefactos extra: vocab.txt/mat/pkl, years.npy, timestamps.{mat,pkl,txt},
    docs_processed.txt, y archivos DTM {mult/seq}.dat (base 0 ó 1 configurable).

Salida por defecto: detm_data/min_df_<N>/

Ejemplo de uso:
  python prep_detm_unificado.py \
    --csv detm_data/docs_metadata.csv \
    --title_col Title --text_col Abstract --time_col Year \
    --data_root detm_data --min_df 10 --max_df 0.5 \
    --default_lang es --stops preprocess/stop_all.txt \
    --stops_extra preprocess/stop_custom.txt \
    --phr_min_count 10 --phr_threshold 10.0 \
    --val_ratio 0.1 --test_ratio 0.1 --seed 21 \
    --years_last 0 --dtm_index_base 0

Requisitos:
  pip install -U spacy gensim scikit-learn scipy pandas numpy
  python -m spacy download es_core_news_md en_core_web_md pt_core_news_md
  (opcional) fastText LID: descargar lid.176.bin
"""
from __future__ import annotations

import argparse
import json
import random
import unicodedata
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy.io import savemat
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from gensim.models.phrases import Phrases, Phraser
from collections import Counter
from functools import lru_cache

# ==== Utilidades: intentar reusar utils.py si existe ========================
try:
    from utils import load_stop as _load_stop  # type: ignore
    from utils import tokenize_spacy as _tokenize_spacy  # type: ignore
except Exception:
    _load_stop = None
    _tokenize_spacy = None

# ---- Fallbacks si no hay utils.py -----------------------------------------
import re
from functools import lru_cache
_WORD = re.compile(r"^[a-zA-ZÀ-ÿ_]+$")

def _fold(s: str) -> str:
    s = s.lower()
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))

def load_stop(paths: Iterable[str]) -> set[str]:
    if _load_stop is not None:
        try:
            return set(_load_stop(paths))  # type: ignore
        except Exception:
            pass
    st: set[str] = set()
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
    pkg_map = {"es": "es_core_news_md", "en": "en_core_web_md", "pt": "pt_core_news_md"}
    pkg = pkg_map.get(lang, "es_core_news_md")
    try:
        # Preferir modelo entrenado (trae lematizador listo)
        return spacy.load(pkg, exclude=["parser", "ner", "textcat"])
    except Exception:
        # Fallback: blank + lemmatizer 'lookup' + initialize()
        nlp = spacy.blank(lang if lang in {"es", "en", "pt"} else "es")
        if "lemmatizer" not in nlp.pipe_names:
            nlp.add_pipe("lemmatizer", config={"mode": "lookup"})
        try:
            nlp.initialize()  # carga tablas desde spacy-lookups-data si está instalado
        except Exception:
            # si no hay tablas, degradamos quitando el lematizador (seguirá tokenizando)
            try:
                nlp.remove_pipe("lemmatizer")
            except Exception:
                pass
        return nlp

_DEF_ALLOWED_POS = {"NOUN", "ADJ"}
_DEF_DROP_ENTS = {"PERSON", "ORG", "FAC"}

def tokenize_spacy(text: str, *, lang: str, stop_set: set[str],
                   allowed_pos: set[str] | None = None,
                   drop_ents: set[str] | None = None) -> list[str]:
    # si tienes utils.tokenize_spacy y quieres priorizarlo, puedes mantener tu try/except anterior aquí
    allowed_pos = (allowed_pos or _DEF_ALLOWED_POS)
    drop_ents = (drop_ents or _DEF_DROP_ENTS)

    nlp = _get_nlp(lang)

    # 1) crear el Doc SIEMPRE antes de usarlo
    try:
        doc = nlp(text)
    except Exception as e:
        # spaCy E1004: faltan tablas del lematizador → inicializa e intenta de nuevo
        if "E1004" in str(e) or "Missing lemmatizer table" in str(e):
            try:
                nlp.initialize()
                doc = nlp(text)
            except Exception:
                # Fallback mínimo sin spaCy: tokenización regex
                raw = re.findall(r"[A-Za-zÀ-ÿ_]+", text)
                return [
                    _fold(t) for t in raw
                    if len(t) > 2 and _WORD.match(_fold(t)) and _fold(t) not in stop_set
                ]
        else:
            raise

    # 2) solo filtrar por POS si existe 'tagger' en el pipeline
    has_pos = ("tagger" in nlp.pipe_names)

    out: list[str] = []
    for t in doc:
        if not t.is_alpha or t.is_stop:
            continue
        if has_pos and t.pos_ not in allowed_pos:
            continue
        if t.ent_type_ in drop_ents:
            continue
        lem = _fold(t.lemma_ or t.text)
        if len(lem) > 2 and _WORD.match(lem) and lem not in stop_set:
            out.append(lem)
    return out


# ==== Core helpers ==========================================================

def set_seed(seed: int = 21) -> None:
    random.seed(seed)
    np.random.seed(seed)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Preproceso unificado para D‑ETM/ETM")
    ap.add_argument("--csv", required=True, help="CSV con columnas de texto/fecha")
    ap.add_argument("--title_col", default="Title")
    ap.add_argument("--text_col", default="Abstract")
    ap.add_argument("--time_col", default="Year")

    ap.add_argument("--data_root", default="detm_data")
    ap.add_argument("--min_df", type=int, default=10)
    ap.add_argument("--max_df", type=float, default=0.5)

    ap.add_argument("--stops", default="preprocess/stop_all.txt")
    ap.add_argument("--stops_extra", default="preprocess/stop_custom.txt")

    ap.add_argument("--default_lang", default="es", choices=["es", "en", "pt"])
    ap.add_argument("--lid_model", default="", help="Ruta a lid.176.bin (opcional)")

    ap.add_argument("--phr_min_count", type=int, default=10)
    ap.add_argument("--phr_threshold", type=float, default=10.0)

    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--test_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=21)

    ap.add_argument("--years_last", type=int, default=0, help="Si >0, filtra a los últimos K años distintos")
    ap.add_argument("--allowed_pos", default="NOUN,ADJ", help="POS permitidos, separados por coma")
    ap.add_argument("--drop_ents", default="PERSON,ORG,FAC", help="NER a excluir, coma‑separado")
    ap.add_argument("--dtm_index_base", type=int, choices=[0,1], default=0, help="Índice para *.dat (0=base cero, 1=base uno)")

    return ap.parse_args()


def read_corpus(csv_path: Path, title_col: str, text_col: str, time_col: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if time_col not in df.columns:
        cand = [c for c in df.columns if c.lower() in {"year", "anio", "año"}]
        if cand:
            time_col = cand[0]
        else:
            raise ValueError(f"No encuentro columna temporal: {time_col}")
    df[title_col] = df[title_col].fillna("").astype(str)
    df[text_col]  = df[text_col].fillna("").astype(str)
    df["combined"] = (df[title_col] + " " + df[text_col]).str.strip()
    years = df[time_col]
    if not np.issubdtype(years.dtype, np.number):
        years = pd.to_datetime(years, errors="coerce").dt.year
    df["year"] = years.astype(int)
    return df[["year", "combined"]]


def maybe_lid_predict(lid_model_path: str, texts: list[str], default_lang: str) -> list[str]:
    if not lid_model_path:
        return [default_lang] * len(texts)
    try:
        import fasttext  # type: ignore
        lid = fasttext.load_model(lid_model_path)
        langs: list[str] = []
        for t in texts:
            lab, prob = lid.predict(t.replace("\n", " ")[:5000])
            iso = lab[0].replace("__label__", "")
            langs.append(iso if iso in {"es", "en", "pt"} else default_lang)
        return langs
    except Exception as e:
        print(f"[lid] aviso: no se pudo usar fastText ({e}). Se usa default_lang={default_lang}.")
        return [default_lang] * len(texts)


def build_bigrams(tokens_list: list[list[str]], min_count=10, threshold=10.0) -> list[list[str]]:
    phrases = Phrases(tokens_list, min_count=min_count, threshold=threshold)
    bigram = Phraser(phrases)
    return [bigram[toks] for toks in tokens_list]


def to_tokens_counts(csr: csr_matrix) -> tuple[np.ndarray, np.ndarray]:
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
    if doc_tokens.size == 0:
        z = np.array([], np.int32)
        return z, z, z, z
    # expandimos por frecuencia y partimos por palabras
    words = np.repeat(doc_tokens, doc_counts)
    if words.size <= 1:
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


# --- I/O helpers ------------------------------------------------------------

def _write_vocab_all(vocab: list[str], out_dir: Path) -> None:
    (out_dir / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    savemat(str(out_dir / "vocab.mat"), {"vocab": np.array(vocab, dtype=object)}, do_compression=True)
    import pickle
    with open(out_dir / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)


def _write_timestamps_all(times_all: np.ndarray, out_dir: Path) -> None:
    savemat(str(out_dir / "timestamps.mat"), {"timestamps": times_all.astype(np.int32)}, do_compression=True)
    import pickle
    with open(out_dir / "timestamps.pkl", "wb") as f:
        pickle.dump(times_all.astype(np.int32), f)
    (out_dir / "timestamps.txt").write_text("\n".join(map(str, times_all.tolist())) + "\n", encoding="utf-8")


def _write_docs_processed(tokens_all: list[list[str]], out_dir: Path) -> None:
    lines = [" ".join(toks) for toks in tokens_all]
    (out_dir / "docs_processed.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _to_mult_lines(tokens_obj: np.ndarray, counts_obj: np.ndarray, index_base: int = 0):
    for tk, ct in zip(tokens_obj, counts_obj):
        if len(tk) == 0:
            yield "0"
            continue
        order = np.argsort(tk, kind="mergesort")
        tk_s = tk[order].astype(int) + index_base
        ct_s = ct[order].astype(int)
        pairs = " ".join(f"{i}:{c}" for i, c in zip(tk_s, ct_s))
        yield f"{len(tk_s)} {pairs}"


def _write_dtm_files(prefix: str, out_dir: Path,
                     tokens_obj: np.ndarray, counts_obj: np.ndarray,
                     times: np.ndarray, n_times: int, index_base: int) -> None:
    order = np.argsort(times, kind="mergesort")
    t_sorted = times[order]
    tok_sorted = tokens_obj[order]
    cnt_sorted = counts_obj[order]

    # seq.dat
    seq_counts = np.bincount(t_sorted, minlength=n_times)
    with open(out_dir / f"{prefix}-seq.dat", "w", encoding="utf-8") as f:
        f.write(str(n_times) + "\n")
        for c in seq_counts.tolist():
            f.write(str(int(c)) + "\n")

    # mult.dat
    with open(out_dir / f"{prefix}-mult.dat", "w", encoding="utf-8") as f:
        for line in _to_mult_lines(tok_sorted, cnt_sorted, index_base=index_base):
            f.write(line + "\n")


def save_mat_tokens_counts(path: Path, name: str, tokens: np.ndarray, counts: np.ndarray, timestamps: np.ndarray | None = None) -> None:
    path.mkdir(parents=True, exist_ok=True)
    savemat(str(path / f"{name}_tokens.mat"), {"tokens": tokens}, do_compression=True)
    savemat(str(path / f"{name}_counts.mat"), {"counts": counts}, do_compression=True)
    if timestamps is not None:
        savemat(str(path / f"{name}_timestamps.mat"), {"timestamps": timestamps.astype(np.int32)}, do_compression=True)


# ==== Main =================================================================

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    allowed_pos = {p.strip().upper() for p in args.allowed_pos.split(',') if p.strip()}
    drop_ents = {e.strip().upper() for e in args.drop_ents.split(',') if e.strip()}

    csv_path = Path(args.csv)
    out_dir  = Path(args.data_root) / f"min_df_{args.min_df}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[info] leyendo CSV: {csv_path}")
    df = read_corpus(csv_path, args.title_col, args.text_col, args.time_col)

    # filtro temporal opcional (últimos K años distintos)
    if args.years_last and args.years_last > 0:
        uniq = np.sort(df["year"].unique())
        sel_years = set(uniq[-args.years_last:])
        df = df[df["year"].isin(sel_years)].reset_index(drop=True)
        print(f"[info] filtro años: últimos {args.years_last} → docs={len(df)} | años={sorted(sel_years)}")

    print("[info] cargando stopwords…")
    stop = load_stop([args.stops, args.stops_extra])

    print("[info] detección de idioma (opcional)…")
    langs = maybe_lid_predict(args.lid_model, df["combined"].tolist(), args.default_lang)

    print("[info] tokenizando con spaCy (lemmas+POS) …")
    tokens_list = [
        tokenize_spacy(txt, lang=lng, stop_set=stop,
                        allowed_pos=allowed_pos, drop_ents=drop_ents)
        for txt, lng in zip(df["combined"].tolist(), langs)
    ]

    # eliminar documentos vacíos tras limpieza
    keep_idx = [i for i, t in enumerate(tokens_list) if len(t) > 0]
    if len(keep_idx) < len(tokens_list):
        df = df.iloc[keep_idx].reset_index(drop=True)
        tokens_list = [tokens_list[i] for i in keep_idx]
        print(f"[info] eliminados {len(l) - len(keep_idx) if (l:=list(range(len(tokens_list)))) is not None else 0} docs vacíos")

    print("[info] bigramas (gensim Phrases)…")
    tokens_list = build_bigrams(tokens_list, min_count=args.phr_min_count, threshold=args.phr_threshold)
  
    # a) ¿quedaron documentos con tokens?
    docs_con_tokens = sum(1 for t in tokens_list if len(t) > 0)
    if docs_con_tokens == 0:
        raise RuntimeError("[error] Todos los documentos quedaron vacíos tras la limpieza. "
                        "Relaja POS (p.ej. agrega VERB), revisa stopwords o baja el umbral de bigramas.")

    # b) ¿existen términos que cumplan min_df?
    df_counts = Counter()
    for toks in tokens_list:
        df_counts.update(set(toks))  # frecuencia documental

    terms_ge_min_df = sum(1 for c in df_counts.values() if c >= args.min_df)
    print(f"[debug] términos con df >= min_df({args.min_df}): {terms_ge_min_df}")

    if terms_ge_min_df == 0:
        print("[aviso] Ningún término supera min_df. Ajustando min_df=1 para continuar…")
        args.min_df = 1

    print("[info] vectorizando (CountVectorizer; min_df/max_df)…")
    vec = CountVectorizer(tokenizer=lambda x: x, preprocessor=lambda x: x, lowercase=False,
                          min_df=args.min_df, max_df=args.max_df)
    X = vec.fit_transform(tokens_list)
    vocab = vec.get_feature_names_out().tolist()
    V = len(vocab)
    print(f"[info] vocab = {V} | docs = {X.shape[0]}")

    # mapear años → índices 0..T-1
    years = df["year"].to_numpy()
    uniq_years = np.sort(np.unique(years))
    year2code = {y: i for i, y in enumerate(uniq_years)}
    times_all = np.array([year2code[y] for y in years], dtype=np.int32)
    np.save(out_dir / "years.npy", uniq_years)

    # split aleatorio reproducible
    n = X.shape[0]
    rng = np.random.default_rng(args.seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_test = int(round(n * args.test_ratio))
    n_val  = int(round(n * args.val_ratio))
    te_idx = idx[:n_test]
    va_idx = idx[n_test:n_test + n_val]
    tr_idx = idx[n_test + n_val:]

    X_tr, X_va, X_te = X[tr_idx], X[va_idx], X[te_idx]
    t_tr, t_va, t_te = times_all[tr_idx], times_all[va_idx], times_all[te_idx]

    # BoW → arrays objeto (tokens, counts)
    tr_tokens, tr_counts = to_tokens_counts(X_tr)
    va_tokens, va_counts = to_tokens_counts(X_va)
    te_tokens, te_counts = to_tokens_counts(X_te)

    # document completion para test
    print("[info] generando mitades H1/H2 para test…")
    te_h1_tokens = np.empty(len(te_tokens), dtype=object)
    te_h1_counts = np.empty(len(te_counts), dtype=object)
    te_h2_tokens = np.empty(len(te_tokens), dtype=object)
    te_h2_counts = np.empty(len(te_counts), dtype=object)
    for i, (tk, ct) in enumerate(zip(te_tokens, te_counts)):
        t1, c1, t2, c2 = split_doc_completion(tk, ct, V, rng)
        te_h1_tokens[i], te_h1_counts[i] = t1, c1
        te_h2_tokens[i], te_h2_counts[i] = t2, c2

    # guardar vocab y metadatos
    _write_vocab_all(vocab, out_dir)

    # guardar .mat por split
    print("[info] guardando .mat (train/valid/test + H1/H2) …")
    save_mat_tokens_counts(out_dir, "bow_tr", tr_tokens, tr_counts, timestamps=t_tr)
    save_mat_tokens_counts(out_dir, "bow_va", va_tokens, va_counts, timestamps=t_va)
    save_mat_tokens_counts(out_dir, "bow_ts", te_tokens, te_counts, timestamps=t_te)

    savemat(str(out_dir / "bow_ts_h1_tokens.mat"), {"tokens": te_h1_tokens}, do_compression=True)
    savemat(str(out_dir / "bow_ts_h1_counts.mat"), {"counts": te_h1_counts}, do_compression=True)
    savemat(str(out_dir / "bow_ts_h2_tokens.mat"), {"tokens": te_h2_tokens}, do_compression=True)
    savemat(str(out_dir / "bow_ts_h2_counts.mat"), {"counts": te_h2_counts}, do_compression=True)

    # artefactos extra
    _write_timestamps_all(times_all, out_dir)
    _write_docs_processed(tokens_list, out_dir)

    # archivos DTM (mult/seq).dat
    n_times = len(uniq_years)
    base = int(args.dtm_index_base)
    _write_dtm_files("dtm_tr", out_dir, tr_tokens, tr_counts, t_tr, n_times, index_base=base)
    _write_dtm_files("dtm_va", out_dir, va_tokens, va_counts, t_va, n_times, index_base=base)
    _write_dtm_files("dtm_ts", out_dir, te_tokens, te_counts, t_te, n_times, index_base=base)
    _write_dtm_files("dtm_ts_h1", out_dir, te_h1_tokens, te_h1_counts, t_te, n_times, index_base=base)
    _write_dtm_files("dtm_ts_h2", out_dir, te_h2_tokens, te_h2_counts, t_te, n_times, index_base=base)

    # meta.json para inspección rápida
    meta = {
        "n_docs": int(n),
        "vocab": int(V),
        "train_docs": int(X_tr.shape[0]),
        "valid_docs": int(X_va.shape[0]),
        "test_docs": int(X_te.shape[0]),
        "val_ratio": float(args.val_ratio),
        "test_ratio": float(args.test_ratio),
        "years_min": int(uniq_years.min()) if len(uniq_years) else None,
        "years_max": int(uniq_years.max()) if len(uniq_years) else None,
        "years": [int(y) for y in uniq_years.tolist()],
        "dtm_index_base": base,
        "allowed_pos": sorted(list(allowed_pos)),
        "drop_ents": sorted(list(drop_ents)),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("[listo] Insumos creados en", out_dir)
    print("       .mat: bow_tr/va/ts + ts_h1/h2 | vocab.* | years.npy | timestamps.* | docs_processed.txt")
    print("       .dat: dtm_{tr,va,ts,ts_h1,ts_h2}-{mult,seq}.dat (index_base=%d)" % base)


if __name__ == "__main__":
    main()
