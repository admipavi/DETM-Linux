#!/usr/bin/env python
"""
Grafica la evolución temporal de las TOP-N palabras por tópico,
usando el beta más reciente y etiquetando con años de years.npy.
Soporta backend interactivo (Qt/Tk) y modo interactivo.
"""

from __future__ import annotations
import argparse, os, math
from pathlib import Path
import numpy as np
import scipy.io

# ── CLI primero (para fijar backend antes de pyplot) ──────────────────────────
p = argparse.ArgumentParser()
p.add_argument("--results_dir", default="results", help="Carpeta del run con *_beta.mat")
p.add_argument("--data_dir",   default="detm_data", help="Raíz de datos (contiene min_df_X)")
p.add_argument("--min_df",     type=int, default=10)
p.add_argument("--top_n",      type=int, default=8,   help="nº de palabras por tópico")
p.add_argument("--cols",       type=int, default=5,   help="columnas en la cuadrícula")
p.add_argument("--backend",    default="",            help="Ej: QtAgg, TkAgg, Agg")
p.add_argument("--interactive", action="store_true",  help="Activa plt.ion() y ventana GUI")
p.add_argument("--save_path",  default="word_evolution.png", help="Ruta de salida PNG (vacío para no guardar)")
args = p.parse_args()

# Backend antes de importar pyplot
import matplotlib as mpl
if args.backend:
    mpl.use(args.backend)  # p.ej. QtAgg/TkAgg para GUI, Agg para solo archivo

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import data  # tu módulo original para cargar vocab, etc.

# ── Localizar beta (*.mat) más reciente (recursivo) ───────────────────────────
results_dir = Path(args.results_dir)
cands = list(results_dir.rglob("*_beta.mat"))
if not cands:
    raise FileNotFoundError(f"No encontré *_beta.mat bajo {results_dir.resolve()}")
beta_file = max(cands, key=lambda p: p.stat().st_mtime)
beta = scipy.io.loadmat(beta_file)["values"]          # K × T × V
K, T, V = beta.shape

# ── Vocabulario y años (labels del eje X) ─────────────────────────────────────
data_dir = Path(args.data_dir) / f"min_df_{args.min_df}"
years = np.load(data_dir / "years.npy")              # shape (T,)
assert len(years) == T, f"T en beta={T} pero years.npy tiene {len(years)}"

vocab, *_ = data.get_data(str(data_dir), temporal=True)
assert V == len(vocab), f"Vocab mismatch: beta.V={V} vs len(vocab)={len(vocab)}"

# ── Figure grid ───────────────────────────────────────────────────────────────
rows = math.ceil(K / args.cols)
fig, axes = plt.subplots(rows, args.cols, figsize=(4*args.cols, 3.2*rows),
                         dpi=100, squeeze=False)

# Interactivo (opcional)
if args.interactive:
    plt.ion()  # modo interactivo para refrescar y permitir GUI

# ── Loop de tópicos ───────────────────────────────────────────────────────────
for k in range(K):
    r, c = divmod(k, args.cols)
    ax = axes[r][c]

    # palabras TOP-N por score medio en el tiempo
    mean_beta = beta[k].mean(axis=0)                 # (V,)
    top_idx = mean_beta.argsort()[-args.top_n:][::-1]

    for idx in top_idx:
        ax.plot(beta[k, :, idx], label=vocab[idx], lw=1.5, marker='o', ms=3.5)

    ax.set_title(f"Topic {k}", fontsize=10)

    # Ticks "bonitos": hasta 10 marcas entre [0..T-1] con labels = years[ticks]
    if T <= 10:
        tick_pos = np.arange(T, dtype=int)
    else:
        tick_pos = np.linspace(0, T-1, num=10, dtype=int)
        tick_pos = np.unique(tick_pos)  # evitar duplicados si T<10

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(years[tick_pos], rotation=45, ha="right")

    # Alternativa (deja que Matplotlib elija hasta N):
    # ax.xaxis.set_major_locator(MaxNLocator(nbins=min(10, T)))

    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False, fontsize=7, ncol=1)

# Apaga ejes sobrantes si la malla es más grande que K
for extra_ax in axes.flatten()[K:]:
    extra_ax.axis("off")

fig.tight_layout()

# Guardar (si se pidió)
if args.save_path:
    out = Path(args.save_path)
    fig.savefig(out, bbox_inches="tight", dpi=150)

# Mostrar ventana (si backend GUI); con Agg no abre ventana
plt.show()
