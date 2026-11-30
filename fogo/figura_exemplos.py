"""Figura de exemplos (validação 2024): nuvem de focos as-of da unidade, focos novos das 24 h seguintes (verdade) e a rosa
de probabilidade dos 8 setores prevista. Uso: python -m fogo.figura_exemplos <modelo_B8> [--n 6] [--saida arquivo.png]"""
import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from pyproj import Transformer  # noqa: E402

from fogo.cache import LAEA  # noqa: E402
from fogo.dados import PACOTE, RAIZ, carregar  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("modelo")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--saida", default=str(RAIZ / "resultados" / "figuras" / "exemplos_direcao.png"))
a = ap.parse_args()
d = carregar("estrito")
P = pd.read_parquet(RAIZ / "resultados" / "preds" / f"B8_{a.modelo}.parquet").set_index("linha")
P = P[P.index.isin(np.flatnonzero(d.split == "validacao"))]
pr = P[[f"p{k}" for k in range(8)]].to_numpy()
pr = pr / pr.sum(1, keepdims=True)
s8 = d.y["setor8"][P.index]
conf = pr.max(1)
acerto = pr.argmax(1) == s8
# metade acertos confiantes, metade erros confiantes, unidades com >= 5 membros
nm = d.mascara[P.index].sum(1)
ok = nm >= 5
ord_ac = np.argsort(-(conf * (acerto & ok)))[: a.n // 2 + a.n % 2]
ord_er = np.argsort(-(conf * (~acerto & ok)))[: a.n // 2]
sel = np.r_[ord_ac, ord_er]
fo = pd.read_parquet(PACOTE / "data/focos", columns=["datetime", "latitude", "longitude"])
tr = Transformer.from_crs("EPSG:4674", LAEA, always_xy=True)
fo["x"], fo["y"] = tr.transform(fo["longitude"].to_numpy(), fo["latitude"].to_numpy())
lon, lat = d.painel["frente_lon"].to_numpy(), d.painel["frente_lat"].to_numpy()
fig = plt.figure(figsize=(3.2 * len(sel), 6.4))
for j, i in enumerate(sel):
    li = P.index[i]
    t_obs = d.idx["dia_operacional"].iat[li] + pd.Timedelta(hours=3)
    cx, cy = tr.transform(lon[li], lat[li])
    pts = d.pontos[li].astype(float)
    m = d.mascara[li]
    ax = fig.add_subplot(2, len(sel), j + 1)
    memb = m & (pts[:, 11] > 0.5)
    nao = m & (pts[:, 11] < 0.5)
    ax.scatter(pts[memb, 0], pts[memb, 1], s=8, c=pts[memb, 2], cmap="Oranges_r", label="membros (escuro = recente)")
    ax.scatter(pts[nao, 0], pts[nao, 1], s=6, c="0.6", marker="x", label="vizinhos 7 d")
    fut = fo[(fo["datetime"] > t_obs) & (fo["datetime"] <= t_obs + pd.Timedelta(hours=24))]
    fut = fut[np.hypot(fut["x"] - cx, fut["y"] - cy) < 8]
    ax.scatter(fut["x"] - cx, fut["y"] - cy, s=14, facecolors="none", edgecolors="red", label="todos os focos das 24 h a ≤ 8 km (inclui saltos)")
    ax.plot(0, 0, "k+", ms=10)
    lim = max(3.0, np.abs(pts[m, :2]).max() * 1.1 if m.any() else 3)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(f"{'acerto' if acerto[i] else 'erro'} — {d.idx['dia_operacional'].iat[li]:%d/%m/%Y}", fontsize=8)
    ax.tick_params(labelsize=6)
    if j == 0:
        ax.legend(fontsize=5, loc="lower left")
    axp = fig.add_subplot(2, len(sel), len(sel) + j + 1, projection="polar")
    th = np.radians(np.arange(8) * 45)
    cores = ["tab:green" if k == int(s8[i]) else "tab:blue" for k in range(8)]
    axp.bar(th, pr[i], width=np.radians(40), color=cores, alpha=0.8)
    axp.set_theta_zero_location("N")
    axp.set_theta_direction(-1)
    axp.set_xticks(th)
    axp.set_xticklabels(["N", "NE", "L", "SE", "S", "SO", "O", "NO"], fontsize=6)
    axp.set_yticklabels([])
    axp.set_title(f"P(setor), conf. {conf[i]:.2f} (verde = verdade)", fontsize=7)
fig.tight_layout()
from pathlib import Path  # noqa: E402

Path(a.saida).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.saida, dpi=150)
print(a.saida)
