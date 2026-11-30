"""LightGBM no referencial do setor, modo só focos: treino RO × treino RO + arco; validação RO 2024."""
import json

import lightgbm as lgb
import numpy as np

from fogo.dados import feats_feitas_a_mao
from fogo.lgbm import PARAMS, salvar
from fogo.lgbm_rel import montar
from fogo.metricas import metricas_b
from fogo.so_focos import carregar_arco, juntar, ro_so_focos
from fogo.dados import carregar

ro = ro_so_focos(carregar("estrito"))
for nome, d in (("ro", ro), ("arco", juntar(ro, carregar_arco(ro.setor.shape[-1])))):
    H = feats_feitas_a_mao(d)
    s8 = d.y["setor8"]
    dirok = ~np.isnan(s8) & (s8 < 8)
    linhas = np.flatnonzero((d.aval_ok | d.treino_ok) & dirok)
    X = montar(d, H, linhas)
    Y = (np.arange(8)[None, :] == s8[linhas, None]).astype(np.float32).reshape(-1)
    tr = np.repeat(d.treino_ok[linhas], 8)
    va = np.repeat((d.split[linhas] == "validacao") & d.aval_ok[linhas], 8)
    vd = (d.split[linhas] == "validacao") & d.aval_ok[linhas]
    av = np.isin(d.split[linhas], ["validacao", "teste", "prospectivo"]) & d.aval_ok[linhas]
    p = {**PARAMS, "num_leaves": 127, "min_child_samples": 300}
    m = lgb.LGBMClassifier(**p, n_jobs=12).fit(X[tr], Y[tr], eval_set=[(X[va], Y[va])],
                                               callbacks=[lgb.early_stopping(100, verbose=False)])
    nota = m.predict(X, raw_score=True).reshape(-1, 8)
    p8 = np.exp(nota - nota.max(1, keepdims=True)); p8 /= p8.sum(1, keepdims=True)
    print(nome, "treino dir:", int(d.treino_ok[linhas].sum()), json.dumps({k: round(v, 4) for k, v in metricas_b(p8[vd], s8[linhas][vd], d.y["az"][linhas][vd]).items()}), flush=True)
    salvar(f"B8_lgbm_rel_sofocos_{nome}", linhas[av], p8[av])
