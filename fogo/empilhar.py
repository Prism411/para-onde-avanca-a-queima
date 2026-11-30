"""Ensemble por média geométrica ponderada (um peso por modelo, compartilhado entre setores → equivariante), pesos
ajustados para minimizar a NLL. Avaliação honesta: GroupKFold(5) por linhagem dentro da validação 2024."""
import sys

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from fogo.avaliar_final import ler
from fogo.dados import carregar
from fogo.metricas import metricas_b

MEMB = sys.argv[1:] or ["Bs_set_polar_oeste_leste", "Br_set_viz_polar_mapa", "lgbm_rel_historico_vizr_deter_mapa_setor",
                        "Br_set_viz_polar", "lgbm_rel_final", "Bs_set_polar_4aux"]
d = carregar("estrito", com_cache=False)
s8 = d.y["setor8"]


def logps(ok):
    L = []
    for n in MEMB:
        df, _ = ler("B8", n)
        P = np.array(df[[f"p{k}" for k in range(8)]].reindex(ok).to_numpy())
        L.append(np.log(np.clip(P / P.sum(1, keepdims=True), 1e-9, None)))
    return np.stack(L, 0)                                              # [M,n,8]


def combina(L, w):
    z = np.tensordot(w, L, 1)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def ajusta(L, st):
    f = lambda w: -np.log(np.clip(combina(L, w)[np.arange(len(st)), st], 1e-12, None)).mean()  # noqa: E731
    return minimize(f, np.full(L.shape[0], 1.0 / L.shape[0]), method="L-BFGS-B", bounds=[(0, 3)] * L.shape[0]).x


ok = np.flatnonzero(d.aval_ok & (d.split == "validacao") & ~np.isnan(s8) & (s8 < 8))
L, st, az = logps(ok), s8[ok].astype(int), d.y["az"][ok]
oof = np.zeros((len(ok), 8))
for a, b in GroupKFold(5).split(ok, groups=d.grupo[ok]):
    oof[b] = combina(L[:, b], ajusta(L[:, a], st[a]))
media = combina(L, np.full(len(MEMB), 1.0 / len(MEMB)))
w = ajusta(L, st)
print("pesos (validação inteira):", dict(zip(MEMB, w.round(3))))
for nome, P in (("média geométrica simples", media), ("pesos ajustados (CV por linhagem)", oof)):
    m = metricas_b(P, st, az)
    print(f"{nome:34s}", {k: round(m[k], 4) for k in ("acerto", "acerto_pm1", "nll", "erro_ang_medio")})
np.save("resultados/pesos_empilhamento.npy", w)
