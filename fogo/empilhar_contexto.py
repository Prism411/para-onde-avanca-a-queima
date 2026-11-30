"""Empilhamento com pesos que dependem do contexto (mistura de especialistas leve, equivariante): o peso do modelo i na
média geométrica é w_i(x) = softplus(g(x)·β_i), com g(x) = [1, log1p(n_focos_acum), desloc. anterior (km), fração de
floresta no entorno, idade da última passagem, mês (sen/cos)]. Ajuste por NLL; avaliação por GroupKFold(5) de linhagem."""
import sys

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from fogo.dados import CACHE, carregar
from fogo.empilhar import combina, logps, MEMB  # noqa: F401  (MEMB vem de sys.argv)
from fogo.metricas import metricas_b

d = carregar("estrito", com_cache=False)
s8 = d.y["setor8"]
ok = np.flatnonzero(d.aval_ok & (d.split == "validacao") & ~np.isnan(s8) & (s8 < 8))
L, st, az = logps(ok), s8[ok].astype(int), d.y["az"][ok]
p = d.painel.iloc[ok]
mapa = np.load(CACHE / "mapa_polar.npy")[ok].astype(np.float32)
flo = mapa[:, 0].mean((1, 2)) / max(mapa.sum(1).mean(), 1e-6)
mes = d.idx["dia_operacional"].dt.month.to_numpy()[ok]
G = np.c_[np.ones(len(ok)), np.log1p(p["n_focos_acum"].to_numpy()), np.nan_to_num(p["desloc_frente_24h_km"].to_numpy()),
          flo, np.nan_to_num(p["ult_pas_dt"].to_numpy()) if "ult_pas_dt" in p else np.zeros(len(ok)),
          np.sin(2 * np.pi * mes / 12), np.cos(2 * np.pi * mes / 12)]
mu, sd = G[:, 1:].mean(0), G[:, 1:].std(0) + 1e-6
G[:, 1:] = (G[:, 1:] - mu) / sd
M, F = L.shape[0], G.shape[1]


def pesos(beta, g):
    return np.logaddexp(0, g @ beta.reshape(M, F).T)                   # softplus, [n, M]


def comb(beta, Lb, g):
    z = np.einsum("nm,mnk->nk", pesos(beta, g), Lb)
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ajusta(Lb, g, s, lam=1e-2):
    b0 = np.zeros((M, F))
    b0[:, 0] = np.log(np.expm1(1.0 / M))
    f = lambda b: -np.log(np.clip(comb(b, Lb, g)[np.arange(len(s)), s], 1e-12, None)).mean() + lam * (b.reshape(M, F)[:, 1:] ** 2).sum()  # noqa: E731
    return minimize(f, b0.ravel(), method="L-BFGS-B").x


oof = np.zeros((len(ok), 8))
for a, b in GroupKFold(5).split(ok, groups=d.grupo[ok]):
    oof[b] = comb(ajusta(L[:, a], G[a], st[a]), L[:, b], G[b])
m = metricas_b(oof, st, az)
print("pesos por contexto (CV por linhagem)", {k: round(m[k], 4) for k in ("acerto", "acerto_pm1", "nll", "erro_ang_medio")})
beta = ajusta(L, G, st).reshape(M, F)
nomes = ["const", "log n_acum", "desloc_ant", "floresta", "ult_pas_dt", "mes_sen", "mes_cos"]
for i, n in enumerate(MEMB):
    print(f"  {n[:45]:45s}", " ".join(f"{nomes[j]}={beta[i, j]:+.2f}" for j in range(F)))
