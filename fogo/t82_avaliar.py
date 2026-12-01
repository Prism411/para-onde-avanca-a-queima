"""T82: ablação σ 0,5 × EMA (sementes 0-2), validação 2024: acerto, ±1, NLL e Δ contra o congelado; desvio entre sementes."""
import re

import numpy as np
import pandas as pd

from fogo.dados import arquivos_preds, carregar

d = carregar("estrito", com_cache=False)
s8 = d.y["setor8"]
ix = np.flatnonzero(d.aval_ok & (d.split == "validacao") & ~np.isnan(s8) & (s8 < 8))
y = s8[ix].astype(int); g = d.grupo[ix]


def preds(nome):
    fs = [f for f in arquivos_preds("B8", nome) if int(re.search(r"_s(\d+)\.parquet$", str(f)).group(1)) <= 2]
    return [pd.read_parquet(f).set_index("linha")[[f"p{k}" for k in range(8)]].reindex(ix).to_numpy() for f in fs]


rng = np.random.default_rng(0)
ug = np.unique(g); idx = {u: np.flatnonzero(g == u) for u in ug}
am = [np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]) for _ in range(1000)]
base = None
for nome in ("Br_set_viz_polar_mapa", "Br_set_viz_polar_mapa_sig05", "Br_set_viz_polar_mapa_ema", "Br_set_viz_polar_mapa_sig05ema", "Br_set_viz_polar_mapa_sig065ema", "Br_set_viz_polar_mapa_sig04ema"):
    Ps = preds(nome); P = np.mean(Ps, 0); P /= P.sum(1, keepdims=True)
    h = (P.argmax(1) == y).astype(float); l = -np.log(P[np.arange(len(y)), y])
    pm1 = (np.abs((P.argmax(1) - y + 4) % 8 - 4) <= 1).mean()
    ind = [100 * (Q.argmax(1) == y).mean() for Q in Ps]
    txt = f"{nome}: {100*h.mean():.1f} % | ±1 {100*pm1:.1f} % | NLL {l.mean():.4f} | sementes {np.mean(ind):.1f} ± {np.std(ind):.2f}"
    if base is None:
        base = (h, l)
    else:
        bh = [(h[s] - base[0][s]).mean() for s in am]; bl = [(l[s] - base[1][s]).mean() for s in am]
        txt += (f" | Δ acerto {100*(h-base[0]).mean():+.2f} [{100*np.percentile(bh,2.5):+.2f}; {100*np.percentile(bh,97.5):+.2f}]"
                f" | Δ NLL {(l-base[1]).mean():+.4f} [{np.percentile(bl,2.5):+.4f}; {np.percentile(bl,97.5):+.4f}]")
    print(txt)
