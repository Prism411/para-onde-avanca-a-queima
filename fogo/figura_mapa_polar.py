"""Figura do mapa polar: uso do solo (grupo dominante em cada célula de 16 direções × 8 raios), focos e a rosa prevista
(GNN com mapa) para 3 unidades da validação com acerto confiante."""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from fogo.dados import CACHE, RAIZ, arquivos_preds, carregar  # noqa: E402
from fogo.mapa_polar import RAIOS  # noqa: E402

d = carregar("estrito")
s8 = d.y["setor8"]
ok = np.flatnonzero(d.aval_ok & (d.split == "validacao") & ~np.isnan(s8) & (s8 < 8))
P = np.mean([pd.read_parquet(f).set_index("linha")[[f"p{k}" for k in range(8)]].reindex(ok).to_numpy()
             for f in arquivos_preds("B8", "Br_set_viz_polar_mapa")], 0)
P = P / P.sum(1, keepdims=True)
hit = P.argmax(1) == s8[ok]
mapa = np.load(CACHE / "mapa_polar.npy")
sel = ok[np.argsort(-(P.max(1) * hit * (d.mascara[ok].sum(1) >= 8)))[:3]]
cores = ListedColormap(["#1b7837", "#a6dba0", "#f6e8c3", "#fdb863", "#c2a5cf", "#4393c3"])
nomes = ["floresta", "savana/campo", "pastagem", "agricultura", "mosaico", "não combustível"]
bordas = np.r_[0, (RAIOS[:-1] + RAIOS[1:]) / 2, RAIOS[-1] + 0.5]
fig = plt.figure(figsize=(12, 4.4))
for j, li in enumerate(sel):
    ax = fig.add_subplot(1, 3, j + 1, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    dom = mapa[li].argmax(0)                                         # [16, 8]
    th = np.radians((np.arange(17) - 1) * 22.5)                       # bordas angulares (direção a = [(a-1)*22,5; a*22,5))
    ax.pcolormesh(th, bordas, dom.T, cmap=cores, vmin=-0.5, vmax=5.5, shading="flat", alpha=0.9)
    p = d.pontos[li].astype(float)
    m = d.mascara[li] & (np.hypot(p[:, 0], p[:, 1]) < bordas[-1])
    ax.scatter(np.arctan2(p[m, 0], p[m, 1]), np.hypot(p[m, 0], p[m, 1]), s=8, c="k", alpha=0.7)
    i = np.flatnonzero(ok == li)[0]
    ang = np.radians(np.arange(8) * 45)
    ax.bar(ang, P[i] / P[i].max() * bordas[-1] * 0.45, width=np.radians(40), bottom=0, color="red", alpha=0.35)
    ax.set_yticklabels([])
    ax.set_xticks(ang)
    ax.set_xticklabels(["N", "NE", "L", "SE", "S", "SO", "O", "NO"], fontsize=7)
    ax.set_title(f"{d.idx['dia_operacional'].iat[li]:%d/%m/%Y} — verdade: setor {int(s8[li])}", fontsize=8)
handles = [plt.Rectangle((0, 0), 1, 1, color=cores(k)) for k in range(6)]
fig.legend(handles + [plt.Line2D([], [], marker="o", ls="", color="k"), plt.Rectangle((0, 0), 1, 1, color="red", alpha=0.35)],
           nomes + ["focos (até 4 km)", "P(setor) prevista"], loc="lower center", ncol=8, fontsize=7)
fig.tight_layout(rect=(0, 0.08, 1, 1))
out = RAIZ / "resultados" / "figuras" / "mapa_polar_exemplos.png"
fig.savefig(out, dpi=150)
print(out)
