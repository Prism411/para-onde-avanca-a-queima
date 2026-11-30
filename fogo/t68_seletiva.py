"""T68: previsão seletiva — acerto e ±1 quando só as queimas mais confiantes recebem direção (cobertura 25/50/75/100 %).
Confiança = maior probabilidade após a temperatura do T66 (T ajustado na validação). Limiares de cobertura fixados na
validação 2024 (quantis da confiança) e aplicados em 2025 e 2026. IC por bootstrap de linhagem."""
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
cv = temp(Pv, T).max(1)
lim = {c: np.quantile(cv, 1 - c) for c in (0.25, 0.5, 0.75)}
lim[1.0] = -1
rng = np.random.default_rng(0)
for sp in ("validacao", "teste", "prospectivo"):
    ix, P = preds(sp); y = s8[ix].astype(int); g = d.grupo[ix]
    Q = temp(P, T); c = Q.max(1); pr = Q.argmax(1)
    dd = np.minimum((pr - y) % 8, 8 - (pr - y) % 8)
    out = []
    for cob in (0.25, 0.5, 0.75, 1.0):
        m = c > lim[cob]
        h = (dd[m] == 0).astype(float); gm = g[m]
        ug = np.unique(gm); idx = {u: np.flatnonzero(gm == u) for u in ug}
        bs = [h[np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])].mean() for _ in range(500)]
        out.append(f"{int(cob*100)}% (real {m.mean()*100:.0f}%, n {m.sum()}): acerto {h.mean()*100:.1f} [{np.percentile(bs,2.5)*100:.1f}; {np.percentile(bs,97.5)*100:.1f}] ±1 {(dd[m]<=1).mean()*100:.1f}")
    print(sp + " | " + " | ".join(out))
