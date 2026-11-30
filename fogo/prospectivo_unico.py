"""Métricas por semente no prospectivo 2026 para modelos únicos (uso: python -m fogo.prospectivo_unico <id> [<id> ...])."""
import sys

import numpy as np
import pandas as pd

from fogo.dados import arquivos_preds, carregar
from fogo.metricas import metricas_b

d = carregar("estrito", com_cache=False)
s8 = d.y["setor8"]
pr = np.flatnonzero(d.aval_ok & (d.split == "prospectivo") & ~np.isnan(s8) & (s8 < 8))
for nome in sys.argv[1:]:
    r = []
    for f in arquivos_preds("B8", nome):
        P = pd.read_parquet(f).set_index("linha")[[f"p{k}" for k in range(8)]].reindex(pr).to_numpy()
        r.append(metricas_b(P / P.sum(1, keepdims=True), s8[pr].astype(int), d.y["az"][pr]))
    m = {k: round(float(np.mean([x[k] for x in r])), 4) for k in ("acerto", "acerto_pm1", "nll", "erro_ang_medio")}
    print(f"{nome} ({len(r)} sem., n={len(pr)}): {m}")
