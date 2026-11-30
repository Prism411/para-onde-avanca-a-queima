"""Tabela do registro: média ± dp por configuração (validação 2024)."""
import json

import pandas as pd

from fogo.dados import RAIZ

r = pd.concat([pd.read_csv(a) for a in (RAIZ / "resultados" / "registro.csv", RAIZ / "resultados" / "nitro" / "registro.csv") if a.exists()], ignore_index=True)
v = pd.json_normalize(r["val"].map(json.loads))
r = pd.concat([r[["id", "semente", "tarefa", "melhor_ep", "dur_s"]], v], axis=1)
for t, cols in (("A", ["auc_pr", "auc_roc", "brier", "log_loss", "ece"]),
                ("B", ["acerto", "acerto_pm1", "top2", "nll", "erro_ang_medio", "map_setores"])):
    s = r[r.tarefa == t]
    if s.empty:
        continue
    g = s.groupby("id", sort=False)
    out = g[cols].mean().round(4).astype(str) + " ±" + g[cols].std().fillna(0).round(4).astype(str)
    out.insert(0, "n_sem", g.size())
    out.insert(1, "ep", g["melhor_ep"].mean().round(1))
    out.insert(2, "min", (g["dur_s"].mean() / 60).round(1))
    print(f"\n== tarefa {t}\n" + out.to_string())
