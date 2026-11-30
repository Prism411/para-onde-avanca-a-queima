"""Congela um modelo de direção: métricas por semente e da média das sementes na validação 2024, teste 2025 e prospectivo
2026, com Δ e IC 95 % (bootstrap por linhagem) contra a referência do pacote (lgbm_estrito) e a climatologia.
Uso: python -m fogo.congelar <id_modelo>  → imprime e grava resultados/congelado_<id>.json"""
import json
import sys

import numpy as np
import pandas as pd

from fogo.dados import RAIZ, arquivos_preds, carregar
from fogo.metricas import metricas_b

nome = sys.argv[1]
d = carregar("estrito", com_cache=False)
s8, az = d.y["setor8"], d.y["az"]
K = ("acerto", "acerto_pm1", "nll", "erro_ang_medio")
rng = np.random.default_rng(0)
saida = {"modelo": nome}


def ler(f, ix):
    P = pd.read_parquet(f).set_index("linha")[[f"p{k}" for k in range(8)]].reindex(ix).to_numpy()
    return P / P.sum(1, keepdims=True)


for sp, rot in (("validacao", "validação 2024"), ("teste", "teste 2025"), ("prospectivo", "prospectivo 2026")):
    ix = np.flatnonzero(d.aval_ok & (d.split == sp) & ~np.isnan(s8) & (s8 < 8))
    st, a, g = s8[ix].astype(int), az[ix], d.grupo[ix]
    fs = arquivos_preds("B8", nome)
    Ps = [ler(f, ix) for f in fs]
    por = [metricas_b(P, st, a) for P in Ps]
    P = np.mean(Ps, 0)
    m = metricas_b(P, st, a)
    ref = ler(arquivos_preds("B8", "lgbm_estrito")[0], ix)
    mr = metricas_b(ref, st, a)
    dh = (P.argmax(1) == st).astype(float) - (ref.argmax(1) == st)
    ug = np.unique(g)
    gi = {u: np.flatnonzero(g == u) for u in ug}
    bs = [dh[np.concatenate([gi[u] for u in rng.choice(ug, len(ug))])].mean() for _ in range(1000)]
    bloco = {"n": int(len(ix)), "n_sementes": len(fs),
             "media_das_sementes": {k: round(m[k], 4) for k in K},
             "por_semente_media": {k: round(float(np.mean([x[k] for x in por])), 4) for k in K},
             "por_semente_dp": {k: round(float(np.std([x[k] for x in por])), 4) for k in K},
             "referencia_lgbm_estrito": {k: round(mr[k], 4) for k in K},
             "delta_acerto_vs_ref": round(float(dh.mean()), 4),
             "delta_acerto_ic95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}
    saida[sp] = bloco
    print(f"{rot} (n={len(ix)}, {len(fs)} sem.): média das sementes {bloco['media_das_sementes']} | por semente "
          f"{bloco['por_semente_media']} ± {bloco['por_semente_dp']['acerto']} | ref {bloco['referencia_lgbm_estrito']} | "
          f"Δ acerto {bloco['delta_acerto_vs_ref']} {bloco['delta_acerto_ic95']}", flush=True)
(RAIZ / "resultados" / f"congelado_{nome}.json").write_text(json.dumps(saida, ensure_ascii=False, indent=1))
