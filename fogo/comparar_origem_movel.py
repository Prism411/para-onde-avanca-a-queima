"""GNN (só focos, Set polar) × LightGBM painel e painel + feitas à mão, por ano de teste da origem móvel (direção)."""
import numpy as np
import pandas as pd

from fogo.dados import RAIZ, carregar
from fogo.metricas import bootstrap, metricas_b

d = carregar("estrito", com_cache=False)
s8 = d.y["setor8"]
dirok = ~np.isnan(s8) & (s8 < 8)
om = RAIZ / "resultados" / "nitro" / "origem_movel"
linhas_out = []
for Y in (2022, 2023, 2024, 2025):
    te = np.flatnonzero(d.aval_ok & (d.ano_linhagem == Y) & dirok)
    lp = np.load(om / f"B8_painel_{Y}.npy")
    lm = np.load(om / f"B8_painel_maos_{Y}.npy")
    from fogo.dados import arquivos_preds
    arqs = arquivos_preds("B8", f"Bom_set_polar_{Y}")
    G = np.mean([pd.read_parquet(f).set_index("linha")[[f"p{k}" for k in range(8)]].reindex(te).to_numpy() for f in arqs], 0)
    print(Y, "sementes:", len(arqs))
    assert not np.isnan(G).any() and len(lp) == len(te)
    G = G / G.sum(1, keepdims=True)
    st, az = s8[te], d.y["az"][te]
    ic = bootstrap(d.grupo[te], lambda ii: {
        "dif_acerto_vs_maos": metricas_b(G[ii], st[ii], az[ii])["acerto"] - metricas_b(lm[ii], st[ii], az[ii])["acerto"],
        "dif_erro_vs_maos": metricas_b(G[ii], st[ii], az[ii])["erro_ang_medio"] - metricas_b(lm[ii], st[ii], az[ii])["erro_ang_medio"],
        "dif_nll_vs_maos": metricas_b(G[ii], st[ii], az[ii])["nll"] - metricas_b(lm[ii], st[ii], az[ii])["nll"]}, n=300, seed=Y)
    mg, mm, mp = metricas_b(G, st, az), metricas_b(lm, st, az), metricas_b(lp, st, az)
    linhas_out.append({"ano": Y, "n": len(te), "lgbm_painel": round(mp["acerto"], 4), "lgbm_maos": round(mm["acerto"], 4),
                       "gnn": round(mg["acerto"], 4), "erro_maos": round(mm["erro_ang_medio"], 1), "erro_gnn": round(mg["erro_ang_medio"], 1),
                       **{k: [round(x, 4) for x in v[1:]] for k, v in ic.items()}})
print(pd.DataFrame(linhas_out).to_string(index=False))

# ---- expansão (A): GNN só focos × LightGBM painel + feitas à mão
from fogo.metricas import metricas_a  # noqa: E402

out_a = []
for Y in (2022, 2023, 2024, 2025):
    te = np.flatnonzero(d.aval_ok & (d.ano_linhagem == Y))
    arqs = __import__("fogo.dados", fromlist=["arquivos_preds"]).arquivos_preds("A", f"Aom_set_{Y}")
    if not arqs:
        continue
    pg = np.mean([pd.read_parquet(f).set_index("linha")["p_bruto"].reindex(te).to_numpy() for f in arqs], 0)
    pm = np.load(om / f"A_painel_maos_{Y}.npy")
    pm = pm[:, 1] if pm.ndim == 2 else pm
    assert len(pm) == len(te), (Y, len(pm), len(te))
    y = d.y["toque24"][te]
    ic = bootstrap(d.grupo[te], lambda ii: {"dif_ap": metricas_a(y[ii], pg[ii])["auc_pr"] - metricas_a(y[ii], pm[ii])["auc_pr"],
                                            "dif_brier": metricas_a(y[ii], pg[ii])["brier"] - metricas_a(y[ii], pm[ii])["brier"]}, n=200, seed=Y)
    out_a.append({"ano": Y, "ap_lgbm_maos": round(metricas_a(y, pm)["auc_pr"], 4), "ap_gnn": round(metricas_a(y, pg)["auc_pr"], 4),
                  **{k: [round(x, 4) for x in v[1:]] for k, v in ic.items()}})
print(pd.DataFrame(out_a).to_string(index=False))
