"""Números que faltam no esqueleto do artigo (roda no Nitro; previsões já salvas, nada é treinado).
Tab. 1 (n exemplos e linhagens por conjunto, meses de 2026); Tab. 2 (climatologia e LightGBM nas 4 métricas);
D2/D4 (ablações com IC por bootstrap de linhagem, validação); D5 (calibração por faixa de confiança);
Fig. 5 (acerto por faixa de deslocamento e fração de erro no setor oposto). Grava resultados/numeros_artigo.json."""
import json

import numpy as np
import pandas as pd

from fogo.dados import RAIZ, arquivos_preds, carregar
from fogo.metricas import metricas_b

d = carregar("estrito", com_cache=False)
s8, az, km = d.y["setor8"], d.y["az"], np.nan_to_num(d.y["desl"])
K = ("acerto", "acerto_pm1", "nll", "erro_ang_medio")
rng = np.random.default_rng(0)
out = {}


def idx(sp):
    return np.flatnonzero(d.aval_ok & (d.split == sp) & ~np.isnan(s8) & (s8 < 8))


def media(nome, ix):
    Ps = [pd.read_parquet(f).set_index("linha")[[f"p{k}" for k in range(8)]].reindex(ix).to_numpy() for f in arquivos_preds("B8", nome)]
    P = np.mean(Ps, 0)
    return P / P.sum(1, keepdims=True), len(Ps)


def boot(dh, g):
    ug = np.unique(g)
    gi = {u: np.flatnonzero(g == u) for u in ug}
    b = [dh[np.concatenate([gi[u] for u in rng.choice(ug, len(ug))])].mean() for _ in range(1000)]
    return [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]


# Tab. 1
out["tab1"] = {}
for sp in ("treino", "validacao", "teste", "prospectivo"):
    m = (d.treino_ok if sp == "treino" else d.aval_ok) & (d.split == sp) & ~np.isnan(s8) & (s8 < 8)
    meses = sorted(set(pd.to_datetime(d.idx["dia_operacional"].to_numpy()[m]).month))
    out["tab1"][sp] = {"exemplos": int(m.sum()), "linhagens": int(len(np.unique(d.grupo[m]))), "meses": meses}
# Tab. 2: referências
for sp in ("validacao", "teste", "prospectivo"):
    ix = idx(sp)
    st, a = s8[ix].astype(int), az[ix]
    for nome in ("climatologia", "lgbm_estrito"):
        P, _ = media(nome, ix)
        out.setdefault("tab2", {}).setdefault(sp, {})[nome] = {k: round(metricas_b(P, st, a)[k], 4) for k in K}
# D2 / D4: ablações na validação
ix = idx("validacao")
st, a, g = s8[ix].astype(int), az[ix], d.grupo[ix]
for rot, (sem, com) in {"referencial_do_setor": ("B_pt", "Br_pt"), "grade_polar": ("Br_set_viz_polar", "Br_set_viz_polar_mapa")}.items():
    Pa, na = media(sem, ix)
    Pb, nb = media(com, ix)
    ma, mb = metricas_b(Pa, st, a), metricas_b(Pb, st, a)
    dh = (Pb.argmax(1) == st).astype(float) - (Pa.argmax(1) == st)
    dn = -np.log(Pb[np.arange(len(st)), st]) + np.log(Pa[np.arange(len(st)), st])
    out.setdefault("ablacao", {})[rot] = {"sem": sem, "com": com, "sementes": [na, nb],
                                          "sem_metricas": {k: round(ma[k], 4) for k in K}, "com_metricas": {k: round(mb[k], 4) for k in K},
                                          "d_acerto": round(float(dh.mean()), 4), "d_acerto_ic": boot(dh, g),
                                          "d_nll": round(float(dn.mean()), 4), "d_nll_ic": boot(dn, g)}
# D5 e Fig. 5 no teste 2025 e na validação, modelo congelado
for sp in ("validacao", "teste"):
    ix = idx(sp)
    st = s8[ix].astype(int)
    P, _ = media("Br_set_viz_polar_mapa", ix)
    c, pr = P.max(1), P.argmax(1)
    hit = pr == st
    q = np.quantile(c, [0, .25, .5, .75, 1])
    faixas = []
    for i in range(4):
        s = (c >= q[i]) & ((c <= q[i + 1]) if i == 3 else (c < q[i + 1]))
        faixas.append({"confianca_media": round(float(c[s].mean()), 3), "acerto": round(float(hit[s].mean()), 3), "n": int(s.sum())})
    bins = np.minimum((c * 10).astype(int), 9)
    ece = float(sum(abs(hit[bins == b].mean() - c[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any()))
    dd = np.minimum((pr - st) % 8, 8 - (pr - st) % 8)
    kmv = km[ix]
    desl = []
    for lo_, hi_, rot in ((0, 0.5, "<0,5"), (0.5, 1, "0,5-1"), (1, 2, "1-2"), (2, 4, "2-4"), (4, 1e9, ">=4")):
        s = (kmv >= lo_) & (kmv < hi_)
        desl.append({"faixa_km": rot, "acerto": round(float(hit[s].mean()), 3), "n": int(s.sum())})
    out.setdefault("calibracao", {})[sp] = {"quartis": faixas, "ece": round(ece, 4)}
    out.setdefault("deslocamento", {})[sp] = {"faixas": desl, "erro_oposto": round(float((dd == 4).mean()), 3),
                                               "erro_oposto_entre_erros": round(float((dd[~hit] == 4).mean()), 3)}
# Revisão (itens 5, 6, 13): erros por distância de setor, faixas de deslocamento juntadas com IC, focos por ano
for sp in ("validacao", "teste"):
    ix = idx(sp)
    st = s8[ix].astype(int)
    g = d.grupo[ix]
    P, _ = media("Br_set_viz_polar_mapa", ix)
    pr = P.argmax(1)
    dd = np.minimum((pr - st) % 8, 8 - (pr - st) % 8)
    err = dd > 0
    dist = {f"d{k}": round(float((dd[err] == k).mean()), 4) for k in (1, 2, 3, 4)}
    dist["por_setor"] = {f"d{k}": round(float((dd[err] == k).mean() / (1 if k == 4 else 2)), 4) for k in (1, 2, 3, 4)}
    hit = (pr == st).astype(float)
    kmv = km[ix]
    faixas = []
    for lo_, hi_, rot in ((0, 1, "<1"), (1, 2, "1-2"), (2, 1e9, ">=2")):
        s_ = (kmv >= lo_) & (kmv < hi_)
        faixas.append({"faixa_km": rot, "acerto": round(float(hit[s_].mean()), 4), "n": int(s_.sum()),
                       "ic95": boot(hit[s_] - 0, g[s_]) if s_.sum() > 30 else None})
    out.setdefault("revisao", {})[sp] = {"erros_por_distancia": dist, "faixas_juntas": faixas}
ano = d.ano_linhagem
from fogo.dados import PACOTE
pk = pd.read_parquet(PACOTE / "data" / "focos", columns=["datetime", "em_ro"])
pk = pk[pk["em_ro"].astype(bool)]
anos = pd.to_datetime(pk["datetime"]).dt.year.value_counts().sort_index()
out["focos_por_ano"] = {int(k): int(v) for k, v in anos.items()}
tt = pd.to_datetime(pk["datetime"])
nk = pd.read_parquet(PACOTE / "data" / "focos", columns=["datetime", "em_ro", "daynight"])
nk = nk[nk["em_ro"].astype(bool) & (nk["daynight"] == "N")]
hn = pd.to_datetime(nk["datetime"]).dt.hour            # datetime já está no horário de Rondônia
out["deteccoes_noturnas"] = {"n": int(len(nk)), "frac_antes_0300": round(float((hn < 3).mean()), 4)}
out["focos_periodo"] = {"treino": int(tt.dt.year.between(2020, 2023).sum()), "validacao": int((tt.dt.year == 2024).sum()),
                        "teste": int((tt.dt.year == 2025).sum()),
                        "prospectivo": int((tt.dt.year == 2026).sum())}   # 2026 vai até outubro (fim dos dados)
out["unidades_treino"] = int(d.treino_ok.sum())        # unidades ativas no termo multirrótulo
(RAIZ / "resultados" / "numeros_artigo.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False))
