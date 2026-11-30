"""T61 — teste de viabilidade do Sentinel-2 (roda no Nitro): validação cruzada por linhagem DENTRO de 2024 (só 2024 tem
S2), árvore regularizada com as variáveis do melhor conjunto, com e sem NDVI/NBR por setor (+ idade da cena), nas linhas
com cena limpa. Também mostra o efeito por idade da cena."""
import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold

import fogo.lgbm as L
from fogo.dados import CACHE, carregar, feats_feitas_a_mao
from fogo.lgbm_rel import montar
from fogo.metricas import metricas_b

d = carregar("estrito")
H = feats_feitas_a_mao(d)
z = np.load(CACHE / "s2_setor_2024.npz")
li_all, S2, idade = z["linhas"], z["X"], z["idade"]
tem = np.isfinite(idade) & np.isfinite(S2).all((1, 2))
li = li_all[tem]
print(f"linhas 2024 com S2: {tem.sum()} de {len(li_all)}; idade mediana da cena {np.median(idade[tem]):.0f} d", flush=True)
s8 = d.y["setor8"]
ex = [np.load(CACHE / f"{e}.npy") for e in ("historico", "vizr", "deter", "mapa_setor", "wc_setor", "ponta", "relevo")]
Xb = montar(d, H, li, ex)
import os
MAXI = float(os.environ.get("S2_IDADE_MAX", "inf"))      # T65: cena mais velha que MAXI dias vira ausente
S2v = S2[tem].copy(); S2v[idade[tem] > MAXI] = np.nan
s2f = np.concatenate([S2v, np.repeat(idade[tem][:, None, None], 8, 1)], -1)
s2f = np.concatenate([s2f, np.roll(s2f, 1, 1) + np.roll(s2f, -1, 1)], -1).reshape(len(li) * 8, -1)
Y = (np.arange(8)[None, :] == s8[li, None]).astype(np.float32).reshape(-1)
st, az, g = s8[li].astype(int), d.y["az"][li], d.grupo[li]
prm = dict(L.PARAMS, min_child_samples=100, reg_lambda=5.0, n_estimators=600)
for nome, X in (("sem S2", Xb), ("com S2", np.c_[Xb, s2f])):
    P = np.zeros((len(li), 8))
    for a, b in GroupKFold(5).split(li, groups=g):
        ia, ib = (a[:, None] * 8 + np.arange(8)).ravel(), (b[:, None] * 8 + np.arange(8)).ravel()
        m = lgb.LGBMClassifier(**prm, n_jobs=8).fit(X[ia], Y[ia])
        zz = m.predict(X[ib], raw_score=True).reshape(-1, 8)
        p = np.exp(zz - zz.max(1, keepdims=True))
        P[b] = p / p.sum(1, keepdims=True)
    mm = metricas_b(P, st, az)
    print(f"{nome}: acerto {mm['acerto']:.4f} ±1 {mm['acerto_pm1']:.4f} NLL {mm['nll']:.4f} erro {mm['erro_ang_medio']:.1f}", flush=True)
    if nome == "sem S2":
        P0 = P.copy()
# Δ pareado com IC (bootstrap por linhagem) e efeito por idade da cena
h0 = (P0.argmax(1) == st).astype(float); h1 = (P.argmax(1) == st).astype(float)
n0 = -np.log(np.clip(P0[np.arange(len(st)), st], 1e-9, None)); n1 = -np.log(np.clip(P[np.arange(len(st)), st], 1e-9, None))
ug = np.unique(g); idx_g = {u: np.flatnonzero(g == u) for u in ug}
rng = np.random.default_rng(0)
bh, bn = [], []
for _ in range(1000):
    s = np.concatenate([idx_g[u] for u in rng.choice(ug, len(ug))])
    bh.append((h1[s] - h0[s]).mean()); bn.append((n1[s] - n0[s]).mean())
print(f"Δ acerto {100*(h1-h0).mean():+.2f} p.p. [{100*np.percentile(bh,2.5):+.2f}; {100*np.percentile(bh,97.5):+.2f}]"
      f" | Δ NLL {(n1-n0).mean():+.4f} [{np.percentile(bn,2.5):+.4f}; {np.percentile(bn,97.5):+.4f}]", flush=True)
ida = idade[tem]
for rot, m_ in (("cena ≤ 3 d", ida <= 3), ("cena > 3 d", ida > 3)):
    print(f"{rot} (n={m_.sum()}): Δ acerto {100*(h1[m_]-h0[m_]).mean():+.2f} p.p. | Δ NLL {(n1[m_]-n0[m_]).mean():+.4f}", flush=True)
