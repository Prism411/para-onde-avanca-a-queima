"""Figura acerto × cobertura (direção): acerto do setor nas X % unidades mais confiantes, teste e prospectivo."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fogo.avaliar_final import ler, temperatura_val  # noqa: E402
from fogo.dados import RAIZ, carregar  # noqa: E402

d = carregar("estrito", com_cache=False)
s8 = d.y["setor8"]
MOD = [("lgbm_estrito", "LightGBM painel (referência)"), ("lgbm_rel_final", "melhor LightGBM"),
       ("Bs_set_polar_arco+Br_set_viz_polar+lgbm_rel_final@T", "ensemble final (GNN + árvore)")]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, split in zip(axs, ("teste", "prospectivo")):
    ok = np.flatnonzero(d.aval_ok & (d.split == split) & ~np.isnan(s8) & (s8 < 8))
    st = s8[ok].astype(int)
    for nome, rot in MOD:
        df, _ = ler("B8", nome.removesuffix("@T"))
        P = np.array(df[[f"p{k}" for k in range(8)]].reindex(ok).to_numpy())
        P = P / P.sum(1, keepdims=True)
        if nome.endswith("@T"):
            T = temperatura_val(d, df)
            P = P ** (1 / T)
            P = P / P.sum(1, keepdims=True)
        o = np.argsort(-P.max(1))
        hit = (P.argmax(1) == st)[o]
        cob = np.arange(1, len(o) + 1) / len(o)
        acc = np.cumsum(hit) / np.arange(1, len(o) + 1)
        m = cob >= 0.05
        ax.plot(cob[m] * 100, acc[m] * 100, label=rot)
    ax.axhline(12.5, color="k", ls="--", lw=0.8, label="acaso (12,5 %)")
    ax.set_xlabel("cobertura: % das unidades com a seta mostrada")
    ax.set_title(f"{split} ({len(ok)} unidade-dia)")
    ax.grid(alpha=0.3)
axs[0].set_ylabel("acerto do setor (%)")
axs[1].legend(fontsize=7)
fig.tight_layout()
out = RAIZ / "resultados" / "figuras" / "acerto_cobertura.png"
fig.savefig(out, dpi=150)
print(out)
