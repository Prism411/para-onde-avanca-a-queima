"""Figura da curva de escala de dados (GNN só focos, validação RO 2024), média ± dp das sementes."""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fogo.dados import RAIZ  # noqa: E402

PTS = [("só RO", 24504, "Bs_set_polar_ro"), ("RO + arco oeste", 47810, "Bs_set_polar_arco"),
       ("RO + oeste + leste", 145163, "Bs_set_polar_oeste_leste"), ("+ 2020 (caixa inteira)", 192607, "Bs_set_polar_4aux")]
r = pd.read_csv(RAIZ / "resultados" / "registro.csv")
nit = RAIZ / "resultados" / "nitro" / "registro.csv"
if nit.exists():
    r = pd.concat([r, pd.read_csv(nit)], ignore_index=True)
r = pd.concat([r[["id", "semente"]], pd.json_normalize(r["val"].map(json.loads))], axis=1).drop_duplicates(["id", "semente"])
fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
for ax, (m, rot, f) in zip(axs, [("acerto", "acerto do setor (%)", 100), ("nll", "NLL (8 setores)", 1),
                                 ("erro_ang_medio", "erro angular médio (°)", 1)]):
    xs = [p[1] / 1000 for p in PTS]
    g = [r[r["id"] == p[2]][m] * f for p in PTS]
    ax.errorbar(xs, [x.mean() for x in g], yerr=[x.std() for x in g], marker="o", capsize=3)
    for x, y, p, n in zip(xs, [x.mean() for x in g], PTS, [len(x) for x in g]):
        ax.annotate(f"{p[0]} ({n} sem.)", (x, y), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("mil linhas de treino com direção (log)")
    ax.set_title(rot, fontsize=9)
    ax.grid(alpha=0.3)
fig.suptitle("Curva de escala de dados — GNN só focos (Set Transformer), validação RO 2024", fontsize=9)
fig.tight_layout()
fig.savefig(RAIZ / "resultados" / "figuras" / "curva_escala.png", dpi=150)
print("ok")
