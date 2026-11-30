"""T66: escala de temperatura (Guo et al., 2017) nas probabilidades da rede congelada (média de 5 sementes).
T ajustado só na validação 2024 (minimiza NLL); aplicado sem mudança no teste 2025 e no prospectivo 2026.
Mede NLL, ECE (10 faixas) e acerto (que não muda), com IC por bootstrap de linhagem para o Δ NLL."""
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


def aplicar(P, T):
    z = np.log(np.clip(P, 1e-9, None)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll_linhas(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-9, None))


def ece(P, y):
    c, acc = P.max(1), (P.argmax(1) == y)
    b = np.minimum((c * 10).astype(int), 9)
    return sum(abs(acc[b == i].mean() - c[b == i].mean()) * (b == i).mean() for i in range(10) if (b == i).any())


ixv, Pv = preds("validacao")
yv = s8[ixv].astype(int)
T = minimize_scalar(lambda t: nll_linhas(aplicar(Pv, t), yv).mean(), bounds=(0.3, 3.0), method="bounded").x
print(f"T ajustado na validação: {T:.3f}")
rng = np.random.default_rng(0)
for sp in ("validacao", "teste", "prospectivo"):
    ix, P = preds(sp)
    y = s8[ix].astype(int); g = d.grupo[ix]
    Q = aplicar(P, T)
    n0, n1 = nll_linhas(P, y), nll_linhas(Q, y)
    ug = np.unique(g); idx = {u: np.flatnonzero(g == u) for u in ug}
    bs = [(n1[s] - n0[s]).mean() for s in (np.concatenate([idx[u] for u in rng.choice(ug, len(ug))]) for _ in range(1000))]
    print(f"{sp}: NLL {n0.mean():.4f} -> {n1.mean():.4f} (Δ {n1.mean()-n0.mean():+.4f} [{np.percentile(bs,2.5):+.4f}; {np.percentile(bs,97.5):+.4f}])"
          f" | ECE {ece(P,y):.3f} -> {ece(Q,y):.3f} | acerto {(P.argmax(1)==y).mean():.4f} = {(Q.argmax(1)==y).mean():.4f}")
