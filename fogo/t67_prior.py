"""T67: combinação da rede congelada com a climatologia do treino: P' ∝ (P^(1/T)) · prior^α.
T e α ajustados só na validação 2024 (minimizam NLL); aplicados sem mudança no teste 2025 e no prospectivo 2026.
Compara com a temperatura sozinha (T66). IC por bootstrap de linhagem para Δ acerto e Δ NLL contra a rede original."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from fogo.dados import arquivos_preds, carregar

d = carregar("estrito", com_cache=False)
s8 = d.y["setor8"]
tr = np.flatnonzero((d.split == "treino") & ~np.isnan(s8) & (s8 < 8))
prior = np.bincount(s8[tr].astype(int), minlength=8) / len(tr)
print("climatologia do treino:", np.round(prior, 3).tolist())


def preds(sp):
    ix = np.flatnonzero(d.aval_ok & (d.split == sp) & ~np.isnan(s8) & (s8 < 8))
    P = np.mean([pd.read_parquet(f).set_index("linha")[[f"p{k}" for k in range(8)]].reindex(ix).to_numpy()
                 for f in arquivos_preds("B8", "Br_set_viz_polar_mapa")], 0)
    return ix, P / P.sum(1, keepdims=True)


def comb(P, T, a):
    z = np.log(np.clip(P, 1e-9, None)) / T + a * np.log(prior)
    z -= z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-9, None))


ixv, Pv = preds("validacao"); yv = s8[ixv].astype(int)
r = minimize(lambda v: nll(comb(Pv, v[0], v[1]), yv).mean(), x0=[0.75, 0.0], bounds=[(0.3, 3), (-2, 3)])
T, a = r.x
print(f"T = {T:.3f}, alfa = {a:.3f}")
rng = np.random.default_rng(0)
for sp in ("validacao", "teste", "prospectivo"):
    ix, P = preds(sp); y = s8[ix].astype(int); g = d.grupo[ix]
    Q = comb(P, T, a)
    h0, h1 = (P.argmax(1) == y).astype(float), (Q.argmax(1) == y).astype(float)
    n0, n1 = nll(P, y), nll(Q, y)
    ug = np.unique(g); idx = {u: np.flatnonzero(g == u) for u in ug}
    amos = [np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]) for _ in range(1000)]
    bh = [(h1[s] - h0[s]).mean() for s in amos]; bn = [(n1[s] - n0[s]).mean() for s in amos]
    print(f"{sp}: acerto {h0.mean():.4f} -> {h1.mean():.4f} (Δ {100*(h1-h0).mean():+.2f} [{100*np.percentile(bh,2.5):+.2f}; {100*np.percentile(bh,97.5):+.2f}])"
          f" | NLL {n0.mean():.4f} -> {n1.mean():.4f} (Δ {(n1-n0).mean():+.4f} [{np.percentile(bn,2.5):+.4f}; {np.percentile(bn,97.5):+.4f}])")
