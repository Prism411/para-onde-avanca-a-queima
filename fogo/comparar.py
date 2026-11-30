"""Comparação pareada na validação 2024 com IC por bootstrap por linhagem.
Uso: python -m fogo.comparar B8 lgbm_rel lgbm_rel_historico   |   python -m fogo.comparar A lgbm_estrito A_todos_s0"""
import sys

import numpy as np
import pandas as pd

from fogo.dados import RAIZ, carregar
from fogo.metricas import bootstrap, metricas_a, metricas_b

tipo, a, b = sys.argv[1:4]
d = carregar("estrito", com_cache=False)
pr = RAIZ / "resultados" / "preds"


def ler(n, ok, cols):
    from fogo.dados import arquivos_preds
    arqs = arquivos_preds(tipo, n)
    x = np.mean([pd.read_parquet(f).set_index("linha")[cols].reindex(ok).to_numpy() for f in arqs], 0)
    return x, len(arqs)


if tipo == "A":
    ok = np.flatnonzero(d.aval_ok & (d.split == "validacao"))
    (pa, na), (pb, nb) = ler(a, ok, "p"), ler(b, ok, "p")
    y = d.y["toque24"][ok]
    fn = lambda ii: {"dif_auc_pr": metricas_a(y[ii], pb[ii])["auc_pr"] - metricas_a(y[ii], pa[ii])["auc_pr"],  # noqa
                     "dif_brier": metricas_a(y[ii], pb[ii])["brier"] - metricas_a(y[ii], pa[ii])["brier"]}
else:
    s8 = d.y["setor8"]
    ok = np.flatnonzero(d.aval_ok & (d.split == "validacao") & ~np.isnan(s8) & (s8 < 8))
    cols = [f"p{k}" for k in range(8)]
    (pa, na), (pb, nb) = ler(a, ok, cols), ler(b, ok, cols)
    pa, pb = pa / pa.sum(1, keepdims=True), pb / pb.sum(1, keepdims=True)
    st, az = s8[ok], d.y["az"][ok]

    def fn(ii):
        ma, mb = metricas_b(pa[ii], st[ii], az[ii]), metricas_b(pb[ii], st[ii], az[ii])
        return {k: mb[k] - ma[k] for k in ("acerto", "acerto_pm1", "nll", "erro_ang_medio")}
ic = bootstrap(d.grupo[ok], fn, n=300)
print(f"{b} ({nb} sem.) − {a} ({na} sem.):", {k: [round(x, 4) for x in v] for k, v in ic.items()})
