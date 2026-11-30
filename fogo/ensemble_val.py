"""Média de probabilidades de vários modelos B8 na validação (diagnóstico rápido)."""
import sys

import numpy as np
import pandas as pd

from fogo.dados import RAIZ, carregar
from fogo.metricas import metricas_b

d = carregar("estrito", com_cache=False)
s8 = d.y["setor8"]
ok = np.flatnonzero(d.aval_ok & (d.split == "validacao") & ~np.isnan(s8) & (s8 < 8))
P = {}
for nome in sys.argv[1:]:
    df = pd.read_parquet(RAIZ / "resultados" / "preds" / f"B8_{nome}.parquet").set_index("linha")
    x = df[[f"p{k}" for k in range(8)]].reindex(ok).to_numpy()
    P[nome] = x / x.sum(1, keepdims=True)
    m = metricas_b(P[nome], s8[ok], d.y["az"][ok])
    print(f"{nome:30s}", {k: round(v, 4) for k, v in m.items() if k in ("acerto", "acerto_pm1", "nll", "erro_ang_medio")})
for nome, Q in (("media_aritmetica", np.mean(list(P.values()), 0)),
                ("media_geometrica", np.exp(np.mean([np.log(np.clip(v, 1e-9, None)) for v in P.values()], 0)))):
    Q = Q / Q.sum(1, keepdims=True)
    m = metricas_b(Q, s8[ok], d.y["az"][ok])
    print(f"{nome:30s}", {k: round(v, 4) for k, v in m.items() if k in ("acerto", "acerto_pm1", "nll", "erro_ang_medio")})
