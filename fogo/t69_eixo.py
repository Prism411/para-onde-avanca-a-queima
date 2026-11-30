"""T69: previsão do eixo (sem sentido): P_eixo[a] = P[a] + P[a+4], a = 0..3; acaso 25 %.
Mede o acerto do eixo para todas as queimas e, como no T68, nas 75 % menos confiantes no setor (as que ficariam
'incertas'), com o limiar de 2024. Temperatura do T66."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from fogo.dados import arquivos_preds, carregar

d = carregar("estrito", com_cache=False)
s8 = d.y["setor8"]


def preds(sp):
    ix = np.flatnonzero(d.aval_ok & (d.split == sp) & ~np.isnan(s8) & (s8 < 8))
    P = np.mean([pd.read_parquet(f).set_index("linha")[[f"p{k}" for k in range(8)]].reindex(ix).to_numpy()
                 for f in arquivos_preds("B8", "Br_set_viz_polar_mapa")], 0)
    return ix, P / P.sum(1, keepdims=True)


def temp(P, T):
    z = np.log(np.clip(P, 1e-9, None)) / T; z -= z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


ixv, Pv = preds("validacao"); yv = s8[ixv].astype(int)
T = minimize_scalar(lambda t: -np.log(temp(Pv, t)[np.arange(len(yv)), yv]).mean(), bounds=(0.3, 3), method="bounded").x
lim = np.quantile(temp(Pv, T).max(1), 0.75)
rng = np.random.default_rng(0)
for sp in ("validacao", "teste", "prospectivo"):
    ix, P = preds(sp); y = s8[ix].astype(int); g = d.grupo[ix]
    Q = temp(P, T); E = Q[:, :4] + Q[:, 4:]
    he = (E.argmax(1) == y % 4).astype(float)
    hs = (Q.argmax(1) == y).astype(float)
    baixo = Q.max(1) <= lim
    def ic(h, m):
        gm = g[m]; hm = h[m]; ug = np.unique(gm); idx = {u: np.flatnonzero(gm == u) for u in ug}
        bs = [hm[np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])].mean() for _ in range(500)]
        return f"{hm.mean()*100:.1f} [{np.percentile(bs,2.5)*100:.1f}; {np.percentile(bs,97.5)*100:.1f}]"
    todos = np.ones(len(y), bool)
    print(f"{sp}: eixo (todas) {ic(he, todos)} | eixo (75% menos confiantes, n {baixo.sum()}) {ic(he, baixo)} | setor nas menos confiantes {ic(hs, baixo)}")
