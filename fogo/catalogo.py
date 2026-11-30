"""Tabela comparável de TODOS os modelos, nas MESMAS linhas da validação 2024 (teste e prospectivo não são lidos).
Direção (B8): previsão média das sementes (ensemble de sementes) e média ± dp por semente; Δ pareado contra a referência
(lgbm_estrito, o LightGBM do pacote) com bootstrap por linhagem (1.000 reamostras).
Expansão (A): AUC-PR, log loss, Brier e ECE da média das sementes, nas linhas comuns a todos.
Saída: resultados/metricas_comparaveis_B.csv e _A.csv (copiados para o vault pelo chamador).
Uso: python -m fogo.catalogo"""
import glob
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from fogo.dados import RAIZ, carregar
from fogo.metricas import metricas_b

PREDS = RAIZ / "resultados" / "preds"
d = carregar("estrito", com_cache=False)
s8 = d.y["setor8"]
ok = np.flatnonzero(d.aval_ok & (d.split == "validacao") & ~np.isnan(s8) & (s8 < 8))
st, az, g = s8[ok].astype(int), d.y["az"][ok], d.grupo[ok]
ug = np.unique(g)
idx_g = {u: np.flatnonzero(g == u) for u in ug}
rng = np.random.default_rng(0)
amostras = [np.concatenate([idx_g[u] for u in rng.choice(ug, len(ug))]) for _ in range(1000)]


def grupos(prefixo):
    ids = {}
    for f in glob.glob(str(PREDS / f"{prefixo}_*.parquet")):
        nome = re.sub(rf"^{prefixo}_", "", f.split("/")[-1][:-8])
        if re.search(r"_recal\d+$|^tmp|^[AB]om_", nome):   # origem móvel: outro protocolo (treino inclui anos ≥ 2024)
            continue
        base = re.sub(r"_s\d+$", "", nome)
        ids.setdefault(base, []).append(f)
    return ids


def ler8(f):
    P = pd.read_parquet(f).set_index("linha")[[f"p{k}" for k in range(8)]].reindex(ok).to_numpy()
    return P / P.sum(1, keepdims=True)


def por_linha(P):
    dd = np.minimum((P.argmax(1) - st) % 8, 8 - (P.argmax(1) - st) % 8)
    return (P.argmax(1) == st).astype(float), -np.log(np.clip(P[np.arange(len(st)), st], 1e-9, None))


linhasB = []
ref = None
gB = grupos("B8")
ordem = ["lgbm_estrito"] + sorted(k for k in gB if k != "lgbm_estrito")
for nome in ordem:
    fs = sorted(gB[nome])
    Ps = [ler8(f) for f in fs]
    if any(np.isnan(P).any() for P in Ps):
        cob = np.mean([~np.isnan(P).any(1) for P in Ps], 0).mean()
        if cob < 0.99:
            linhasB.append({"modelo": nome, "n_sementes": len(fs), "obs": f"cobre {cob:.0%} das linhas (outro recorte)"})
            continue
        Ps = [np.nan_to_num(P, nan=1 / 8) for P in Ps]
    P = np.mean(Ps, 0)
    m = metricas_b(P, st, az)
    por_sem = [metricas_b(x, st, az) for x in Ps]
    lin = {"modelo": nome, "n_sementes": len(fs)}
    for k in ("acerto", "acerto_pm1", "nll", "erro_ang_medio"):
        lin[k] = round(m[k], 4)
        lin[f"{k}_sem_media"] = round(float(np.mean([x[k] for x in por_sem])), 4)
        lin[f"{k}_sem_dp"] = round(float(np.std([x[k] for x in por_sem])), 4)
    h, n = por_linha(P)
    if ref is None:
        ref = (h, n)
    dh, dn = h - ref[0], n - ref[1]
    bh = np.array([dh[s].mean() for s in amostras])
    bn = np.array([dn[s].mean() for s in amostras])
    lin.update({"d_acerto_vs_ref": round(dh.mean(), 4), "d_acerto_ic": f"[{np.percentile(bh, 2.5):.4f}; {np.percentile(bh, 97.5):.4f}]",
                "d_nll_vs_ref": round(dn.mean(), 4), "d_nll_ic": f"[{np.percentile(bn, 2.5):.4f}; {np.percentile(bn, 97.5):.4f}]"})
    linhasB.append(lin)
tb = pd.DataFrame(linhasB)
tb.to_csv(RAIZ / "resultados" / "metricas_comparaveis_B.csv", index=False)

# expansão
y = d.y["toque24"]
nf = np.nan_to_num(d.y["nfocos"])
va = np.flatnonzero(d.aval_ok & (d.split == "validacao") & ~np.isnan(y))
gA = grupos("A")
cols = {}
for nome, fs in gA.items():
    ps = [pd.read_parquet(f).set_index("linha").reindex(va) for f in sorted(fs)]
    cols[nome] = (np.mean([p["p"].to_numpy() for p in ps], 0),
                  np.mean([p["p_aux"].to_numpy() for p in ps], 0) if "p_aux" in ps[0] else None, len(fs))
comum = np.ones(len(va), bool)
for nome, (p, _, _) in cols.items():
    if np.isfinite(p).mean() > 0.99:
        comum &= np.isfinite(p)
linhasA = []
for nome, (p, pa, n) in sorted(cols.items()):
    if np.isfinite(p).mean() <= 0.99:
        linhasA.append({"modelo": nome, "n_sementes": n, "obs": "outro recorte (origem móvel ou subconjunto)"})
        continue
    t, q = y[va][comum], np.clip(p[comum], 1e-6, 1 - 1e-6)
    bins = np.minimum((q * 10).astype(int), 9)
    ece = sum(abs(t[bins == b].mean() - q[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    lin = {"modelo": nome, "n_sementes": n, "auc_pr": round(average_precision_score(t, q), 4),
           "log_loss": round(log_loss(t, q), 4), "brier": round(brier_score_loss(t, q), 4), "ece": round(ece, 4)}
    if pa is not None and "aux10" in nome:
        lin["ap_10focos"] = round(average_precision_score(nf[va][comum] >= 10, pa[comum]), 4)
    linhasA.append(lin)
ta = pd.DataFrame(linhasA)
ta.to_csv(RAIZ / "resultados" / "metricas_comparaveis_A.csv", index=False)
print(f"B: {len(tb)} modelos em {len(ok)} linhas | A: {len(ta)} modelos em {comum.sum()} linhas")
