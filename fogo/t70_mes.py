"""T70: acerto da rede congelada e do LightGBM por mês (validação 2024 e prospectivo 2026), com IC por bootstrap de linhagem
para o acerto da rede e o Δ contra o LightGBM. Diagnóstico de ponto fraco sazonal."""
import numpy as np
import pandas as pd

from fogo.dados import arquivos_preds, carregar

d = carregar("estrito", com_cache=False)
s8 = d.y["setor8"]
mes = pd.to_datetime(d.idx["dia_operacional"]).dt.month.to_numpy()


def media(nome, ix):
    P = np.mean([pd.read_parquet(f).set_index("linha")[[f"p{k}" for k in range(8)]].reindex(ix).to_numpy()
                 for f in arquivos_preds("B8", nome)], 0)
    return P / P.sum(1, keepdims=True)


rng = np.random.default_rng(0)
for sp in ("validacao", "prospectivo"):
    ix = np.flatnonzero(d.aval_ok & (d.split == sp) & ~np.isnan(s8) & (s8 < 8))
    y = s8[ix].astype(int); g = d.grupo[ix]; m = mes[ix]
    hr = (media("Br_set_viz_polar_mapa", ix).argmax(1) == y).astype(float)
    hl = (media("lgbm_estrito", ix).argmax(1) == y).astype(float)
    print(f"== {sp}")
    for mm in range(1, 13):
        k = m == mm
        if k.sum() < 60: continue
        gk = g[k]; ug = np.unique(gk); idx = {u: np.flatnonzero(gk == u) for u in ug}
        dk = hr[k] - hl[k]
        bs = [dk[np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])].mean() for _ in range(500)]
        print(f"mes {mm:2d} n {k.sum():5d} | rede {hr[k].mean()*100:5.1f} | lgbm {hl[k].mean()*100:5.1f} | Δ {dk.mean()*100:+5.1f} [{np.percentile(bs,2.5)*100:+.1f}; {np.percentile(bs,97.5)*100:+.1f}]")
