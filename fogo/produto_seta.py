"""Produto da direção (validação 2024, calibração por GroupKFold(5) por linhagem dentro de 2024):
A1 — arco conformal: menor arco CONTÍGUO de setores cuja probabilidade soma ≥ τ, com τ calibrado para cobertura 80/90 %;
A2 — seta com abstenção: limiar de confiança escolhido para um acerto-alvo (±1 setor ≥ 75 %);
B1 — portão de movimento: P(direção definida | toque) por LightGBM, combinado com a confiança da direção.
Uso: python -m fogo.produto_seta [modelo_B8 ...]  (padrão: ensemble v2)"""
import sys

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from fogo.avaliar_final import ler
from fogo.dados import carregar, feats_feitas_a_mao

NOME = sys.argv[1] if len(sys.argv) > 1 else "Bs_set_polar_oeste_leste+Br_set_viz_polar_mapa+lgbm_rel_historico_vizr_deter_mapa_setor"
d = carregar("estrito")
s8 = d.y["setor8"]
ok = np.flatnonzero(d.aval_ok & (d.split == "validacao") & ~np.isnan(s8) & (s8 < 8))
df, _ = ler("B8", NOME)
P = np.array(df[[f"p{k}" for k in range(8)]].reindex(ok).to_numpy())
P = P / P.sum(1, keepdims=True)
st = s8[ok].astype(int)
g = d.grupo[ok]
dobras = list(GroupKFold(5).split(ok, groups=g))


def arco(p, tau):
    """menor arco contíguo (centro, largura) com soma ≥ tau; devolve máscara [8]."""
    melhor = None
    for w in range(1, 9):
        for c in range(8):
            idx = [(c + j) % 8 for j in range(w)]
            if p[idx].sum() >= tau:
                if melhor is None or p[idx].sum() > melhor[1]:
                    melhor = (idx, p[idx].sum())
        if melhor is not None:
            m = np.zeros(8, bool)
            m[melhor[0]] = True
            return m
    return np.ones(8, bool)


print("== A1 — arco conformal (cobertura calibrada por CV, largura média em setores)")
for alvo in (0.8, 0.9):
    cob, larg = [], []
    for a, b in dobras:
        taus = np.linspace(0.2, 0.99, 80)
        cob_a = [np.mean([arco(P[i], t)[st[i]] for i in a[::3]]) for t in taus]
        t = taus[np.argmax(np.array(cob_a) >= alvo)] if max(cob_a) >= alvo else 0.99
        ms = np.array([arco(P[i], t) for i in b])
        cob.append(ms[np.arange(len(b)), st[b]].mean())
        larg.append(ms.sum(1).mean())
    print(f"  alvo {alvo:.0%}: cobertura obtida {np.mean(cob):.3f}, largura média {np.mean(larg):.2f} setores "
          f"({np.mean(larg) * 45:.0f}°) [8 setores = sem informação]")

print("== A2 — seta com abstenção (±1 setor como acerto)")
conf = P.max(1)
pm1 = np.minimum((P.argmax(1) - st) % 8, 8 - (P.argmax(1) - st) % 8) <= 1
for alvo in (0.65, 0.70, 0.75):
    cob, acc = [], []
    for a, b in dobras:
        ths = np.quantile(conf[a], np.linspace(0, 0.98, 99))
        ok_th = [t for t in ths if pm1[a][conf[a] >= t].mean() >= alvo]
        t = ok_th[0] if ok_th else ths[-1]
        m = conf[b] >= t
        cob.append(m.mean())
        acc.append(pm1[b][m].mean() if m.any() else np.nan)
    print(f"  alvo ±1 ≥ {alvo:.0%}: seta em {np.mean(cob):.1%} das unidades, ±1 obtido {np.nanmean(acc):.3f}")

print("== B1 — portão de movimento P(direção definida | toque)")
toque = d.y["toque24"] == 1
dirdef = ~np.isnan(s8) & (s8 < 8)
X = np.c_[d.painel.to_numpy(np.float32), feats_feitas_a_mao(d).to_numpy()]
tr = d.treino_ok & toque
va = d.aval_ok & toque & (d.split == "validacao")
mdl = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=100, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=8)
mdl.fit(X[tr], dirdef[tr], eval_set=[(X[va], dirdef[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
pv = mdl.predict_proba(X[va])[:, 1]
print(f"  AUC-PR de 'vai andar' {average_precision_score(dirdef[va], pv):.3f} (prevalência {dirdef[va].mean():.3f})")
va_idx = np.flatnonzero(va)
# avaliação honesta do portão em TODAS as linhas com toque: seta certa só se a direção é definida e o setor bate
import pandas as pd
from fogo.dados import arquivos_preds
Q = np.mean([pd.read_parquet(f).set_index("linha")[[f"p{k}" for k in range(8)]].reindex(va_idx).to_numpy()
             for f in arquivos_preds("BM", "Br_set_viz_polar_mapa")], 0)
Q = Q / Q.sum(1, keepdims=True)
conf_all = Q.max(1)
s_all = s8[va_idx]
certo = (~np.isnan(s_all)) & (s_all < 8) & (Q.argmax(1) == np.nan_to_num(s_all, nan=-1).astype(int))
dif = np.minimum((Q.argmax(1) - np.nan_to_num(s_all, nan=0).astype(int)) % 8, 8 - (Q.argmax(1) - np.nan_to_num(s_all, nan=0).astype(int)) % 8)
certo1 = (~np.isnan(s_all)) & (s_all < 8) & (dif <= 1)
print(f"  linhas com toque na validação: {len(va_idx)}; direção definida em {dirdef[va_idx].mean():.1%}")
for nome, score in (("só confiança", conf_all), ("P(anda) × confiança", pv * conf_all), ("só P(anda)", pv)):
    o = np.argsort(-score)
    print(f"  {nome:22s}", " | ".join(f"top{q}%: certo {certo[o[:int(len(o) * q / 100)]].mean():.3f} ±1 {certo1[o[:int(len(o) * q / 100)]].mean():.3f}"
                                         for q in (10, 25, 50)))
