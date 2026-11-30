"""Leitura do FOGO-RO + cache, alinhados pela ordem do cache (dia, unidade)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fogo.cache import SETOR_EST, SETOR_RETRO

RAIZ = Path(__file__).resolve().parents[1]
PACOTE = RAIZ / "dados" / "fogo-ro-v1.1.0"
CACHE = RAIZ / "cache"
# ângulos do painel que giram junto com a aumentação C8 (pares sen/cos)
ANGULOS = [("eixo_azimute_graus_sin", "eixo_azimute_graus_cos"),
           ("desloc_frente_24h_az_sin", "desloc_frente_24h_az_cos"),
           ("vento_para_graus_d1_sin", "vento_para_graus_d1_cos")]
VETORES = [("u10_d1", "v10_d1")]


def papeis(pk: Path = PACOTE) -> dict:
    c = pd.read_csv(pk / "dicionario/colunas.csv")
    e = c[c["caminho"] == "data/evento_dia/"]
    return dict(zip(e["coluna"], e["papel"]))


def features_painel(conjunto: str, pk: Path = PACOTE) -> list[str]:
    """Entradas de `evento_dia_modelo` filtradas pelo papel (estrito | retro = estrito + retrospectivo)."""
    pap = papeis(pk)
    ok = {"estrito"} if conjunto == "estrito" else {"estrito", "retrospectivo"}
    fm = open(pk / "dicionario/features_modelo.txt").read().split()

    def papel(f):
        return pap.get(f, pap.get(f.removesuffix("_sin").removesuffix("_cos"), "?"))

    falt = [f for f in fm if papel(f) == "?"]
    assert not falt, falt
    return [f for f in fm if papel(f) in ok]


@dataclass
class Dados:
    idx: pd.DataFrame          # unidade_id, dia_operacional (ordem do cache)
    painel: pd.DataFrame       # entradas numéricas cruas (sem padronizar)
    nomes: list
    split: np.ndarray
    treino_ok: np.ndarray      # treino sem embargo, cobertura ok
    aval_ok: np.ndarray        # cobertura ok (avaliação)
    grupo: np.ndarray          # grupo_linhagem_final (só bootstrap/agrupamento)
    ano_linhagem: np.ndarray
    dia: np.ndarray            # índice do dia (para lotes por dia)
    y: dict
    setor: np.ndarray          # [N, 8, F_SE]
    pontos: np.ndarray
    mascara: np.ndarray
    passagens: np.ndarray
    viz: np.ndarray
    arestas: np.ndarray        # [2, E] em índices de linha globais (mesmo dia)
    coords: object = None      # [N, 2] lon/lat da frente (quando o painel não as traz)


def carregar(conjunto: str = "estrito", pk: Path = PACOTE, cache: Path = CACHE, com_cache: bool = True) -> Dados:
    idx = pd.read_parquet(cache / "indice.parquet")
    idx["dia_operacional"] = pd.to_datetime(idx["dia_operacional"])
    nomes = features_painel(conjunto, pk)
    m = pd.read_parquet(pk / "data/evento_dia_modelo")
    m["dia_operacional"] = pd.to_datetime(m["dia_operacional"])
    m = idx.merge(m, on=["unidade_id", "dia_operacional"], how="left", validate="1:1")
    assert len(m) == len(idx) and m["split"].notna().all()
    extra = pd.read_parquet(pk / "data/evento_dia", columns=["unidade_id", "dia_operacional", "grupo_linhagem_final",
                                                             "y_setor8_24h", "y_desloc_az_24h"])
    extra["dia_operacional"] = pd.to_datetime(extra["dia_operacional"])
    extra = idx.merge(extra, on=["unidade_id", "dia_operacional"], how="left", validate="1:1")
    painel = m[nomes].copy()
    for c in painel.columns:
        if isinstance(painel[c].dtype, pd.CategoricalDtype):
            painel[c] = painel[c].cat.codes.astype("float32")
    painel = painel.astype("float32")
    uni = pd.read_parquet(pk / "data/unidades.parquet", columns=["unidade_id", "primeiro_foco"])
    ano_lin = extra[["grupo_linhagem_final"]].merge(uni, left_on="grupo_linhagem_final", right_on="unidade_id",
                                                    how="left")["primeiro_foco"]
    ano_lin = pd.to_datetime(ano_lin).dt.year.fillna(idx["dia_operacional"].dt.year).to_numpy()
    cob = m["cobertura_alvo_ok"].astype(bool).to_numpy()
    split = m["split"].astype(str).to_numpy()
    emb = m["embargo_fronteira"].astype(bool).to_numpy()
    y = {
        "toque24": m["y_toque_24h"].astype("float32").fillna(np.nan).to_numpy(np.float32),
        "toque72": m["y_toque_72h"].astype("float32").to_numpy(np.float32),
        "nfocos": m["y_n_focos_novos_24h"].astype("float32").to_numpy(np.float32),
        "setor8": extra["y_setor8_24h"].astype("float32").to_numpy(np.float32),   # NaN sem direção definida
        "az": extra["y_desloc_az_24h"].astype("float32").to_numpy(np.float32),
        "def24": m["y_def_24h"].astype(bool).to_numpy(),
        "desl": m["y_desloc_km_24h"].astype("float32").to_numpy(np.float32),
    }
    st = pd.read_parquet(pk / "data/evento_dia_setor", columns=["unidade_id", "dia_operacional", "setor", "y_setor_24h"]
                         + SETOR_EST + SETOR_RETRO)
    st["dia_operacional"] = pd.to_datetime(st["dia_operacional"])
    key = idx.reset_index().rename(columns={"index": "linha"})
    st = st.merge(key, on=["unidade_id", "dia_operacional"], how="inner")
    cols = SETOR_EST + (SETOR_RETRO if conjunto != "estrito" else [])
    setor = np.zeros((len(idx), 8, len(cols)), np.float32)
    ysec = np.full((len(idx), 8), np.nan, np.float32)
    li, sk = st["linha"].to_numpy(), st["setor"].to_numpy(np.int64)
    setor[li, sk] = st[cols].to_numpy(np.float32)
    ysec[li, sk] = st["y_setor_24h"].astype("float32").to_numpy()
    y["setores"] = ysec
    dia = pd.factorize(idx["dia_operacional"])[0]
    d = Dados(idx=idx, painel=painel, nomes=nomes, split=split, treino_ok=(split == "treino") & ~emb & cob & y["def24"],
              aval_ok=cob & y["def24"], grupo=extra["grupo_linhagem_final"].to_numpy(), ano_linhagem=ano_lin,
              dia=dia, y=y, setor=setor, pontos=None, mascara=None, passagens=None, viz=None, arestas=None)
    if com_cache:
        P, M, S, V, E = [], [], [], [], []
        for f in sorted(cache.glob("ano=*.npz")):
            z = np.load(f)
            P.append(z["pontos"]); M.append(z["mascara"]); S.append(z["passagens"]); V.append(z["viz"])
            E.append(z["arestas"])
        d.pontos, d.mascara = np.concatenate(P), np.concatenate(M)
        d.passagens, d.viz = np.concatenate(S), np.concatenate(V)
        d.arestas = np.concatenate(E, axis=1)
        assert len(d.pontos) == len(idx)
    return d


def feats_feitas_a_mao(d: Dados) -> pd.DataFrame:
    """Controle 2: a mesma informação dos ramos, achatada para o LightGBM (núcleos de excitação por setor,
    contagem/FRP recentes por setor, momentos da nuvem, última passagem)."""
    out = {}
    cnt = np.expm1(d.viz[:, 0].astype(np.float32))        # [N, 8, 14] contagem por setor e dia
    frp = np.expm1(d.viz[:, 1].astype(np.float32))
    dias = np.arange(cnt.shape[-1]) + 0.5
    for tau in (0.5, 2.0, 7.0):                            # núcleo exponencial (dias): estilo Hawkes
        w = np.exp(-dias / tau)
        ex = (cnt * w).sum(-1)
        for k in range(8):
            out[f"exc_tau{tau}_s{k}"] = ex[:, k]
        out[f"exc_tau{tau}_tot"] = ex.sum(1)
    for k in range(8):
        out[f"frp7d_s{k}"] = frp[:, k, :7].sum(-1)
    p = d.pontos.astype(np.float32)
    m = d.mascara
    memb = m & (p[..., 11] > 0.5)
    fr = memb & (p[..., 12] > 0.5)
    nm = m & (p[..., 11] < 0.5)
    for nome, mk in (("memb", memb), ("frente", fr), ("naomemb", nm)):
        n = mk.sum(1).clip(1)
        mx = (p[..., 0] * mk).sum(1) / n
        my = (p[..., 1] * mk).sum(1) / n
        out[f"{nome}_n"] = mk.sum(1)
        out[f"{nome}_mx"], out[f"{nome}_my"] = mx, my
        out[f"{nome}_sxx"] = ((p[..., 0] - mx[:, None]) ** 2 * mk).sum(1) / n
        out[f"{nome}_syy"] = ((p[..., 1] - my[:, None]) ** 2 * mk).sum(1) / n
        out[f"{nome}_sxy"] = ((p[..., 0] - mx[:, None]) * (p[..., 1] - my[:, None]) * mk).sum(1) / n
    az = np.degrees(np.arctan2(p[..., 0], p[..., 1])) % 360
    sec = (((az + 22.5) % 360) // 45).astype(np.int64)
    for nome, mk in (("frente", fr), ("naomemb", nm)):
        for k in range(8):
            out[f"{nome}_s{k}"] = ((sec == k) & mk).sum(1)
    ps = d.passagens.astype(np.float32)
    out["ult_pas_dx"], out["ult_pas_dy"], out["ult_pas_dt"] = ps[:, -1, 3], ps[:, -1, 4], ps[:, -1, 0]
    out["pen_pas_dx"], out["pen_pas_dy"] = ps[:, -2, 3], ps[:, -2, 4]
    out["n_passagens_cache"] = ps[:, :, 7].sum(1)
    return pd.DataFrame(out).astype("float32")


def arquivos_preds(prefixo: str, nome: str) -> list:
    """Previsões de um modelo: `<prefixo>_<nome>.parquet` (determinístico) ou as sementes `<prefixo>_<nome>_s<N>.parquet`
    (exatamente; não pega derivados como `_s0_recal14`)."""
    import re
    pr = RAIZ / "resultados" / "preds"
    unico = pr / f"{prefixo}_{nome}.parquet"
    if unico.exists():
        return [unico]
    padrao = re.compile(rf"^{re.escape(prefixo)}_{re.escape(nome)}_s\d+\.parquet$")
    return sorted(f for f in pr.iterdir() if padrao.match(f.name))
