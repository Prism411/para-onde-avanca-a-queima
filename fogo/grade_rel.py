"""Grade pequena de hiperparâmetros do LightGBM no referencial do setor (alvo setor8), só na validação 2024."""
import itertools
import json

import lightgbm as lgb
import numpy as np

from fogo.dados import CACHE, carregar, feats_feitas_a_mao
from fogo.lgbm import PARAMS, salvar
from fogo.lgbm_rel import montar
from fogo.metricas import metricas_b

d = carregar("estrito")
H = feats_feitas_a_mao(d)
ext = [np.load(CACHE / "historico.npy")]
s8 = d.y["setor8"]
dirok = ~np.isnan(s8) & (s8 < 8)
linhas = np.flatnonzero((d.aval_ok | d.treino_ok) & dirok)
X = montar(d, H, linhas, ext)
Y = (np.arange(8)[None, :] == s8[linhas, None]).astype(np.float32).reshape(-1)
tr = np.repeat(d.treino_ok[linhas], 8)
va = np.repeat((d.split[linhas] == "validacao") & d.aval_ok[linhas], 8)
vd = (d.split[linhas] == "validacao") & d.aval_ok[linhas]
av = np.isin(d.split[linhas], ["validacao", "teste", "prospectivo"]) & d.aval_ok[linhas]
melhor = None
for nl, mc, cs, lr in itertools.product([15, 31, 127], [50, 300], [0.5, 0.8], [0.03]):
    p = {**PARAMS, "num_leaves": nl, "min_child_samples": mc, "colsample_bytree": cs, "learning_rate": lr}
    m = lgb.LGBMClassifier(**p, n_jobs=12).fit(X[tr], Y[tr], eval_set=[(X[va], Y[va])],
                                               callbacks=[lgb.early_stopping(100, verbose=False)])
    nota = m.predict(X, raw_score=True).reshape(-1, 8)
    p8 = np.exp(nota - nota.max(1, keepdims=True)); p8 /= p8.sum(1, keepdims=True)
    mv = metricas_b(p8[vd], s8[linhas][vd], d.y["az"][linhas][vd])
    print(json.dumps({"nl": nl, "mc": mc, "cs": cs, "it": m.best_iteration_,
                      **{k: round(mv[k], 4) for k in ("acerto", "acerto_pm1", "nll", "erro_ang_medio")}}), flush=True)
    if melhor is None or mv["nll"] < melhor[0]:
        melhor = (mv["nll"], (nl, mc, cs), p8)
print("melhor por NLL:", melhor[:2])
salvar("B8_lgbm_rel_ajustado", linhas[av], melhor[2][av])
