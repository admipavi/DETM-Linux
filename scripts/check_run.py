#!/usr/bin/env python3
import argparse, os, glob, pickle, numpy as np, pandas as pd
from pathlib import Path

def load_mat_any(path):
    """Carga .mat (v5 por scipy; si es v7.3 HDF5, intenta h5py). Devuelve dict-like."""
    try:
        from scipy.io import loadmat
        return loadmat(path)
    except Exception as e:
        # SciPy no lee v7.3 -> intenta h5py
        try:
            import h5py
            d = {}
            with h5py.File(path, "r") as f:
                def _to_np(x):
                    return np.array(x, dtype=np.float64)
                # Volcamos solo datasets numéricos
                for k in f.keys():
                    try:
                        d[k] = _to_np(f[k][()])
                    except Exception:
                        pass
            if not d:
                raise
            return d
        except Exception as e2:
            raise RuntimeError(f"No pude leer {path} con scipy ni h5py: {e} / {e2}")

def pick_beta_array(md):
    """Devuelve la primera ndarray 3D grande encontrada."""
    candidates = []
    for k, v in md.items():
        if isinstance(v, np.ndarray) and v.ndim == 3 and v.size > 0:
            candidates.append((v.size, k, v))
    if not candidates:
        raise RuntimeError(f"No encontré ninguna matriz 3D en el .mat. Keys: {list(md.keys())}")
    # la de mayor tamaño primero
    candidates.sort(reverse=True)
    size, key, arr = candidates[0]
    return key, arr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="carpeta de resultados (p.ej. results/grid_k20_20250924_162322)")
    ap.add_argument("--vocab", required=True, help="ruta a detm_data/min_df_10/vocab.pkl")
    ap.add_argument("--topn", type=int, default=10)
    ap.add_argument("--export_csv", action="store_true", help="exporta topics_topN.csv")
    args = ap.parse_args()

    run = Path(args.run)
    assert run.is_dir(), f"No existe la carpeta: {run}"

    mats = sorted(glob.glob(str(run / "*_beta.mat")))
    if not mats:
        # ayuda de diagnóstico
        print(f"[X] No encontré *_beta.mat en {run}")
        print("[i] Contenido de la carpeta:")
        for p in run.iterdir():
            print(" -", p.name)
        return

    beta_path = mats[0]
    print(f"[✓] Leyendo: {beta_path}")
    md = load_mat_any(beta_path)

    key, beta = pick_beta_array(md)  # K x T x V
    K, T, V = beta.shape
    print(f"[✓] beta key='{key}'  shape: K={K}  T={T}  V={V}")

    with open(args.vocab, "rb") as f:
        vocab = pickle.load(f)
    print(f"[✓] vocab len={len(vocab)}  match_vocab_V={len(vocab)==V}")

    # Muestra rápida
    idx = beta[0, 0].argsort()[-args.topn:][::-1]
    print(f"[→] Top{args.topn} topic=0 time=0:")
    print([vocab[i] for i in idx])

    if args.export_csv:
        rows = []
        for k in range(K):
            for t in range(T):
                top = beta[k, t].argsort()[-args.topn:][::-1]
                rows.append({"topic": k, "time": t, **{f"w{i+1}": vocab[j] for i, j in enumerate(top)}})
        out = run / f"topics_top{args.topn}.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"[✓] CSV exportado: {out}")

if __name__ == "__main__":
    main()
