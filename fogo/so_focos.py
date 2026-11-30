"""Modo "só focos" e aumento de dados com o arco oeste (dataset AUXILIAR, separado do FOGO-RO, que continua só RO).

Nos dois conjuntos, o painel usa só features do replay que vêm dos focos, com a MESMA regra de vazio (NaN → 0 +
indicador). No FOGO-RO v1.1 essas células vazias por definição foram preenchidas (última passagem etc.); aqui elas voltam
a vazio pelas células listadas em `proveniencia/preenchimentos/painel.parquet`, para ficar igual ao replay do arco.
Sem localização absoluta (frente_lon/lat), sem ambiente, MapBiomas ou camadas territoriais (não existem no arco):
covariáveis de setor = 0 nos dois. Validação e teste: FOGO-RO (RO 2024 e 2025).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from fogo.dados import PACOTE, RAIZ, Dados, carregar

COLS = ["tipo_unidade", "idade_h", "horas_desde_ultimo_foco", "dia_no_risco", "n_focos_acum", "n_focos_24h",
        "n_focos_72h", "n_dias_com_foco", "n_passagens_acum", "n_passagens_24h", "tendencia_focos_3d",
        "frp_viirs_soma_24h", "frp_viirs_max_24h", "frp_viirs_mediana_24h", "frp_viirs_soma_acum", "frp_viirs_max_acum",
        "frac_conf_alta_24h", "frac_conf_baixa_acum", "frac_noturno_24h", "foco_ultima_noite", "scan_medio_24h",
        "area_acum_km2", "area_frente_24h_km2", "cresc_area_24h_km2", "raio_max_km", "raio_frente_km", "compacidade",
        "eixo_azimute_graus", "alongamento", "desloc_frente_24h_az", "desloc_frente_24h_km", "mesclas_acum",
        "n_unidades_ativas_5km", "n_focos_nao_membros_5km_72h"]
ARCO = RAIZ / "dados" / "arco"
CACHE_ARCO = RAIZ / "cache_arco"


def montar_painel(df: pd.DataFrame) -> pd.DataFrame:
    """df com COLS crus (NaN onde vazio por definição) + dia_operacional → painel numérico sem NaN."""
    out = pd.DataFrame(index=df.index)
    for c in COLS:
        if c == "tipo_unidade":
            out[c] = (df[c].astype(str) == "pendente").astype("float32")
        elif c in ("eixo_azimute_graus", "desloc_frente_24h_az"):
            a = np.radians(pd.to_numeric(df[c], errors="coerce").to_numpy(float))
            out[f"{c}_sin"] = np.nan_to_num(np.sin(a))
            out[f"{c}_cos"] = np.nan_to_num(np.cos(a))
        else:
            out[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    out["ind_sem_foco_24h"] = (pd.to_numeric(df["n_focos_24h"]) == 0).astype("float32")
    out["ind_eixo_indefinido"] = pd.to_numeric(df["eixo_azimute_graus"], errors="coerce").isna().astype("float32")
    out["ind_sem_frente_anterior"] = pd.to_numeric(df["desloc_frente_24h_az"], errors="coerce").isna().astype("float32")
    doy = pd.to_datetime(df["dia_operacional"]).dt.dayofyear.to_numpy()
    out["doy_sin"], out["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    return out.fillna(0.0).astype("float32")


def ro_so_focos(d: Dados) -> Dados:
    """Painel do FOGO-RO restrito às COLS, com os preenchimentos da v1.1 desfeitos."""
    ed = pd.read_parquet(PACOTE / "data/evento_dia", columns=["unidade_id", "dia_operacional"] + COLS)
    ed["dia_operacional"] = pd.to_datetime(ed["dia_operacional"])
    pre = pd.read_parquet(PACOTE / "proveniencia/preenchimentos/painel.parquet",
                          columns=["unidade_id", "dia_operacional", "tabela", "coluna"])
    pre = pre[(pre["tabela"] == "evento_dia") & pre["coluna"].isin(COLS)]
    pre["dia_operacional"] = pd.to_datetime(pre["dia_operacional"])
    ed = d.idx.merge(ed, on=["unidade_id", "dia_operacional"], how="left", validate="1:1")
    pos = d.idx.reset_index().merge(pre, on=["unidade_id", "dia_operacional"])
    for c, g in pos.groupby("coluna"):
        ed.loc[g["index"].to_numpy(), c] = np.nan
    P = montar_painel(ed)
    coords = np.c_[d.painel["frente_lon"].to_numpy(), d.painel["frente_lat"].to_numpy()]
    return replace(d, painel=P, nomes=list(P.columns), setor=np.zeros_like(d.setor), coords=coords)


def carregar_arco(n_setor_feats: int, nome: str = "arco") -> Dados:
    ARCO = RAIZ / "dados" / nome
    CACHE_ARCO = RAIZ / f"cache_{nome}"
    idx = pd.read_parquet(CACHE_ARCO / "indice.parquet")
    idx["dia_operacional"] = pd.to_datetime(idx["dia_operacional"])
    nu = pd.read_parquet(ARCO / "pacote/data/evento_dia")
    nu["dia_operacional"] = pd.to_datetime(nu["dia_operacional"])
    nu = idx.merge(nu, on=["unidade_id", "dia_operacional"], how="left", validate="1:1")
    P = montar_painel(nu)
    t_obs = nu["dia_operacional"] + pd.Timedelta(hours=3)
    fora_ro = nu["frac_em_ro"].fillna(0).to_numpy() == 0
    no_prazo = (t_obs + pd.Timedelta(hours=72) < pd.Timestamp("2024-01-01")).to_numpy()
    def24 = nu["y_toque_24h"].notna().to_numpy()
    y24 = nu["y_toque_24h"].astype("float32").to_numpy(np.float32)
    s8 = pd.to_numeric(nu["y_setor8_24h"], errors="coerce").to_numpy(np.float32)
    st = pd.read_parquet(ARCO / "pacote/data/evento_dia_setor_alvo.parquet")
    st["dia_operacional"] = pd.to_datetime(st["dia_operacional"])
    key = idx.reset_index().rename(columns={"index": "linha"})
    st = st.merge(key, on=["unidade_id", "dia_operacional"])
    ysec = np.full((len(idx), 8), np.nan, np.float32)
    ysec[st["linha"].to_numpy(), st["setor"].to_numpy(np.int64)] = st["y_setor_24h"].astype("float32").to_numpy()
    ok = fora_ro & no_prazo & def24
    zs = [np.load(f) for f in sorted(CACHE_ARCO.glob("ano=*.npz"))]
    z = {k: np.concatenate([q[k] for q in zs], axis=1 if k == "arestas" else 0)
         for k in ("pontos", "mascara", "passagens", "viz", "arestas")}
    return Dados(idx=idx, painel=P, nomes=list(P.columns), split=np.where(ok, "treino", "fora"),
                 treino_ok=ok, aval_ok=np.zeros(len(idx), bool), grupo=(f"{nome}_" + nu["unidade_id"].astype(str)).to_numpy(),
                 ano_linhagem=nu["dia_operacional"].dt.year.to_numpy(), dia=pd.factorize(idx["dia_operacional"])[0],
                 y={"toque24": y24, "toque72": nu["y_toque_72h"].astype("float32").to_numpy(np.float32),
                    "nfocos": np.zeros(len(idx), np.float32), "setor8": s8,
                    "az": pd.to_numeric(nu["y_desloc_az_24h"], errors="coerce").to_numpy(np.float32),
                    "def24": def24, "setores": ysec,
                    "desl": pd.to_numeric(nu["y_desloc_km_24h"], errors="coerce").fillna(0).to_numpy(np.float32)},
                 setor=np.zeros((len(idx), 8, n_setor_feats), np.float32), pontos=z["pontos"], mascara=z["mascara"],
                 passagens=z["passagens"], viz=z["viz"], arestas=z["arestas"],
                 coords=np.c_[nu["frente_lon"].to_numpy(), nu["frente_lat"].to_numpy()])


def juntar(a: Dados, b: Dados) -> Dados:
    """RO primeiro, arco depois (dias do arco deslocados para não se misturarem aos de RO)."""
    n = len(a.split)
    cat = np.concatenate
    return Dados(idx=pd.concat([a.idx, b.idx], ignore_index=True),
                 painel=pd.concat([a.painel, b.painel[a.painel.columns]], ignore_index=True), nomes=a.nomes,
                 split=cat([a.split, b.split]), treino_ok=cat([a.treino_ok, b.treino_ok]),
                 aval_ok=cat([a.aval_ok, b.aval_ok]), grupo=cat([a.grupo.astype(str), b.grupo.astype(str)]),
                 ano_linhagem=cat([a.ano_linhagem, b.ano_linhagem]), dia=cat([a.dia, b.dia + a.dia.max() + 1]),
                 y={k: cat([a.y[k], b.y[k]]) for k in a.y}, setor=cat([a.setor, b.setor]),
                 pontos=cat([a.pontos, b.pontos]), mascara=cat([a.mascara, b.mascara]),
                 passagens=cat([a.passagens, b.passagens]), viz=cat([a.viz, b.viz]),
                 arestas=cat([a.arestas, b.arestas + n], axis=1), coords=cat([a.coords, b.coords]))


def preparar(cfg: dict) -> Dados:
    d = ro_so_focos(carregar("estrito"))
    aux = cfg.get("arco")
    if aux:
        for nome in (["arco"] if aux is True else list(aux)):   # true = arco oeste; lista = vários auxiliares
            d = juntar(d, carregar_arco(d.setor.shape[-1], nome))
    return d


def preparar_completo_com_arco(cfg: dict) -> Dados:
    """FOGO-RO com TODAS as features + auxiliares (arco) com as features que não têm = 0 e `ind_auxiliar` = 1.
    Covariáveis de setor reais em RO e 0 no arco. Validação/teste continuam só RO."""
    ro = carregar(cfg.get("conjunto", "estrito"))
    ro.coords = np.c_[ro.painel["frente_lon"].to_numpy(), ro.painel["frente_lat"].to_numpy()]
    cols = list(ro.painel.columns) + ["ind_auxiliar"]
    ro.painel = ro.painel.assign(ind_auxiliar=0.0)[cols]
    nomes = cfg.get("arco")
    for nome in (["arco"] if nomes is True else list(nomes)):
        b = carregar_arco(ro.setor.shape[-1], nome)
        b.painel = b.painel.reindex(columns=cols, fill_value=0.0).assign(ind_auxiliar=1.0)[cols].astype("float32")
        ro = juntar(ro, b)
    ro.nomes = cols
    return ro
