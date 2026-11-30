"""Monta o cache de tensores do FOGO-RO para os modelos (tudo as-of em t_obs = D 03:00 PVH).

Por linha (unidade, dia) do painel:
  pontos   [P, F_PT]  nuvem de focos: membros as-of + focos não membros a <= R_VIZ km da frente nos últimos 7 dias
  passag   [S, F_PS]  últimas S passagens da unidade (membros agrupados por satélite e janela de 20 min)
  viz      [2, 8, 14] focos (contagem e FRP) por setor e por dia nos 14 dias antes de t_obs, a <= R_VIZ km
  setor    [8, F_SE]  covariáveis do anel por setor (estritas) + vento a favor (retrospectiva, última coluna)
Por dia: arestas entre unidades ativas a <= R_GRAFO km (k <= K_GRAFO).

Uso: python -m fogo.cache --pacote dados/fogo-ro-v1.1.0 --saida cache
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

LAEA = "+proj=laea +lat_0=-10.9 +lon_0=-62.8 +ellps=GRS80 +units=km"
P_MAX, P_MEMB = 128, 96          # teto da nuvem e vagas reservadas aos membros
S_MAX = 16                       # passagens
R_VIZ, DIAS_VIZ, DIAS_PT = 10.0, 14, 7
R_GRAFO, K_GRAFO = 15.0, 16
SAT = {"SNPP": 0, "NOAA20": 1, "NOAA21": 2}
CONF = {"baixa": 0.0, "normal": 0.5, "alta": 1.0}
F_PT = 13   # dx dy idade logfrp sat3 noite scan track conf membro frente
F_PS = 8    # dt_h logn logfrp dx dy logn_acum noite presente
SETOR_EST = ["mb_frac_floresta_setor", "mb_frac_savana_campo_setor", "mb_frac_pastagem_setor",
             "mb_frac_agricultura_setor", "mb_frac_silvicultura_setor", "mb_frac_mosaico_setor",
             "mb_frac_nao_combustivel_setor", "mb_frac_nao_observado_setor", "barreira_frac_setor",
             "dist_borda_floresta_min_setor_km"]
SETOR_RETRO = ["vento_cos_setor_d1"]


def setor_de(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Octante 0..7 do azimute (0 = norte, horário) do vetor (dx leste, dy norte)."""
    az = np.degrees(np.arctan2(dx, dy)) % 360.0
    return (((az + 22.5) % 360.0) // 45.0).astype(np.int64)


class Focos:
    """Focos validados com coordenadas LAEA, ordenados por instante."""

    def __init__(self, fo: pd.DataFrame):
        fo = fo.sort_values("datetime", kind="stable").reset_index(drop=True)
        tr = Transformer.from_crs("EPSG:4674", LAEA, always_xy=True)
        x, y = tr.transform(fo["longitude"].to_numpy(), fo["latitude"].to_numpy())
        self.t = fo["datetime"].to_numpy("datetime64[s]")
        self.x, self.y = np.asarray(x), np.asarray(y)
        self.frp = np.log1p(np.clip(fo["frp"].to_numpy(float), 0, None))
        self.sat = fo["satellite"].map(SAT).fillna(0).to_numpy(np.int64)
        self.noite = (fo["daynight"] == "N").to_numpy(float)
        self.scan = fo["scan"].to_numpy(float)
        self.track = fo["track"].to_numpy(float)
        self.conf = fo["confidence"].map(CONF).fillna(0.5).to_numpy(float)
        self.unid = fo["unidade_ao_chegar"].to_numpy(object)
        idx = defaultdict(list)
        for i, u in enumerate(self.unid):
            if isinstance(u, str):
                idx[u].append(i)
        self.por_unidade = {u: np.asarray(v, dtype=np.int64) for u, v in idx.items()}  # já em ordem de tempo


def filhos_por_sobrevivente(li: pd.DataFrame) -> dict:
    ch = defaultdict(list)
    m = li[li["tipo"] != "criacao"]
    for t, s, a in m[["instante", "unidade_sobrevivente", "unidade_absorvida"]].itertuples(index=False):
        if isinstance(a, str) and a != s:
            ch[s].append((np.datetime64(t, "s"), a))
    return ch


def membros_asof(u: str, t_obs: np.datetime64, F: Focos, ch: dict) -> np.ndarray:
    """Índices (em F) dos focos-membro de u em t_obs: fecho das mesclas com instante <= t_obs."""
    out, pilha, vistos = [], [u], set()
    while pilha:
        v = pilha.pop()
        if v in vistos:
            continue
        vistos.add(v)
        arr = F.por_unidade.get(v)
        if arr is not None:
            k = np.searchsorted(F.t[arr], t_obs, side="right")
            if k:
                out.append(arr[:k])
        pilha.extend(a for (ti, a) in ch.get(v, ()) if ti <= t_obs)
    return np.sort(np.concatenate(out)) if out else np.zeros(0, np.int64)


def feats_pontos(ids, membro, cx, cy, t_obs, F: Focos) -> np.ndarray:
    idade = (t_obs - F.t[ids]).astype("timedelta64[s]").astype(float) / 3600.0
    o = np.zeros((len(ids), F_PT), np.float32)
    o[:, 0] = F.x[ids] - cx
    o[:, 1] = F.y[ids] - cy
    o[:, 2] = idade / 24.0
    o[:, 3] = F.frp[ids]
    o[np.arange(len(ids)), 4 + F.sat[ids]] = 1.0
    o[:, 7] = F.noite[ids]
    o[:, 8] = F.scan[ids]
    o[:, 9] = F.track[ids]
    o[:, 10] = F.conf[ids]
    o[:, 11] = membro
    o[:, 12] = (idade <= 24.0).astype(np.float32)
    return o


def feats_passagens(memb, cx, cy, t_obs, F: Focos) -> np.ndarray:
    o = np.zeros((S_MAX, F_PS), np.float32)
    if len(memb) == 0:
        return o
    tt = F.t[memb].astype("int64") // 1200  # janelas de 20 min
    chave = tt * 4 + F.sat[memb]
    uniq, inv = np.unique(chave, return_inverse=True)
    n = np.bincount(inv)
    frp = np.bincount(inv, weights=np.expm1(F.frp[memb]))
    sx = np.bincount(inv, weights=F.x[memb]) / n
    sy = np.bincount(inv, weights=F.y[memb]) / n
    tmax = np.zeros(len(uniq))
    np.maximum.at(tmax, inv, F.t[memb].astype("int64").astype(float))
    noite = np.bincount(inv, weights=F.noite[memb]) / n
    ordem = np.argsort(tmax)
    nacum = np.cumsum(n[ordem])
    sel = ordem[-S_MAX:]
    nac = nacum[-S_MAX:]
    k = len(sel)
    o[S_MAX - k:, 0] = (t_obs.astype("int64") - tmax[sel]) / 3600.0 / 24.0
    o[S_MAX - k:, 1] = np.log1p(n[sel])
    o[S_MAX - k:, 2] = np.log1p(frp[sel])
    o[S_MAX - k:, 3] = sx[sel] - cx
    o[S_MAX - k:, 4] = sy[sel] - cy
    o[S_MAX - k:, 5] = np.log1p(nac)
    o[S_MAX - k:, 6] = noite[sel]
    o[S_MAX - k:, 7] = 1.0
    return o


def construir_dia(linhas: pd.DataFrame, F: Focos, ch: dict, rng: np.random.Generator):
    """Tensores das linhas de um dia (todas com o mesmo t_obs). Só usa focos com t <= t_obs."""
    t_obs = np.datetime64(linhas["t_obs"].iat[0], "s")
    n = len(linhas)
    pts = np.zeros((n, P_MAX, F_PT), np.float16)
    msk = np.zeros((n, P_MAX), bool)
    pas = np.zeros((n, S_MAX, F_PS), np.float16)
    viz = np.zeros((n, 2, 8, DIAS_VIZ), np.float32)
    nmemb = np.zeros(n, np.int64)
    # focos da janela de vizinhança (t_obs - 14 d, t_obs]
    a = np.searchsorted(F.t, t_obs - np.timedelta64(DIAS_VIZ * 86400, "s"), side="right")
    b = np.searchsorted(F.t, t_obs, side="right")
    jan = np.arange(a, b)
    arv = cKDTree(np.c_[F.x[jan], F.y[jan]]) if len(jan) else None
    cxs, cys = linhas["fx"].to_numpy(), linhas["fy"].to_numpy()
    for i, (u, cx, cy) in enumerate(zip(linhas["unidade_id"].to_numpy(), cxs, cys)):
        memb = membros_asof(u, t_obs, F, ch)
        nmemb[i] = len(memb)
        viz_ids = jan[arv.query_ball_point([cx, cy], R_VIZ)] if arv is not None else np.zeros(0, np.int64)
        if len(viz_ids):
            dt = (t_obs - F.t[viz_ids]).astype("timedelta64[s]").astype(float) / 86400.0
            dia = np.clip(dt.astype(np.int64), 0, DIAS_VIZ - 1)
            sec = setor_de(F.x[viz_ids] - cx, F.y[viz_ids] - cy)
            np.add.at(viz[i, 0], (sec, dia), 1.0)
            np.add.at(viz[i, 1], (sec, dia), np.expm1(F.frp[viz_ids]))
        # nuvem: membros mais recentes + não membros recentes (7 d)
        m_sel = memb[-P_MEMB:] if len(memb) > P_MEMB else memb
        nm = np.setdiff1d(viz_ids, memb, assume_unique=False)
        if len(nm):
            nm = nm[F.t[nm] > t_obs - np.timedelta64(DIAS_PT * 86400, "s")]
        vagas = P_MAX - len(m_sel)
        if len(memb) > len(m_sel) and len(nm) < vagas:  # sobra vaga: membros antigos, amostrados
            antigos = memb[:-P_MEMB]
            extra = min(vagas - len(nm), len(antigos))
            m_sel = np.sort(np.concatenate([rng.choice(antigos, extra, replace=False), m_sel]))
            vagas = P_MAX - len(m_sel)
        nm = nm[-vagas:] if len(nm) > vagas else nm
        ids = np.concatenate([m_sel, nm])
        fl = np.concatenate([np.ones(len(m_sel)), np.zeros(len(nm))])
        k = len(ids)
        if k:
            pts[i, :k] = feats_pontos(ids, fl, cx, cy, t_obs, F)
            msk[i, :k] = True
        pas[i] = feats_passagens(memb, cx, cy, t_obs, F)
    viz[:, 0] = np.log1p(viz[:, 0])
    viz[:, 1] = np.log1p(viz[:, 1])
    # grafo do dia
    xy = np.c_[cxs, cys]
    arestas = np.zeros((2, 0), np.int64)
    if n > 1:
        t = cKDTree(xy)
        d, j = t.query(xy, k=min(K_GRAFO + 1, n), distance_upper_bound=R_GRAFO)
        src, dst = [], []
        for i in range(n):
            for dd, jj in zip(np.atleast_1d(d[i]), np.atleast_1d(j[i])):
                if jj < n and jj != i and np.isfinite(dd):
                    src.append(jj)
                    dst.append(i)
        arestas = np.array([src, dst], np.int64).reshape(2, -1)
    return pts, msk, pas, viz.astype(np.float16), arestas, nmemb


def main():
    global P_MAX, P_MEMB
    ap = argparse.ArgumentParser()
    ap.add_argument("--pacote", type=Path, required=True)
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--anos", type=int, nargs="*")
    ap.add_argument("--p_max", type=int, default=P_MAX)
    ap.add_argument("--p_memb", type=int, default=P_MEMB)
    args = ap.parse_args()
    P_MAX, P_MEMB = args.p_max, args.p_memb
    pk, out = args.pacote, args.saida
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fo = pd.read_parquet(pk / "data/focos", columns=["datetime", "latitude", "longitude", "satellite", "confidence",
                                                     "frp", "scan", "track", "daynight", "unidade_ao_chegar"])
    F = Focos(fo)
    ch = filhos_por_sobrevivente(pd.read_parquet(pk / "data/linhagem.parquet"))
    ed = pd.read_parquet(pk / "data/evento_dia", columns=["unidade_id", "dia_operacional", "frente_lon", "frente_lat",
                                                         "n_focos_acum"])
    ed["dia_operacional"] = pd.to_datetime(ed["dia_operacional"])
    ed = ed.sort_values(["dia_operacional", "unidade_id"], kind="stable").reset_index(drop=True)
    ed["t_obs"] = (ed["dia_operacional"] + pd.Timedelta(hours=3)).to_numpy("datetime64[s]")
    tr = Transformer.from_crs("EPSG:4674", LAEA, always_xy=True)
    ed["fx"], ed["fy"] = tr.transform(ed["frente_lon"].to_numpy(), ed["frente_lat"].to_numpy())
    ed[["unidade_id", "dia_operacional"]].to_parquet(out / "indice.parquet")
    print(f"focos {len(F.t)} linhas {len(ed)} ({time.time()-t0:.0f}s)", flush=True)
    anos = args.anos or sorted(ed["dia_operacional"].dt.year.unique())
    rng = np.random.default_rng(0)
    for ano in anos:
        sub = ed[ed["dia_operacional"].dt.year == ano]
        if sub.empty:
            continue
        P, M, S, V, E, NM, linha = [], [], [], [], [], [], []
        for _, g in sub.groupby("dia_operacional", sort=True):
            p, m, s, v, e, nm = construir_dia(g, F, ch, rng)
            base = int(g.index[0])
            assert (g.index.to_numpy() == np.arange(base, base + len(g))).all()
            P.append(p); M.append(m); S.append(s); V.append(v); E.append(e + base); NM.append(nm)
        nmemb = np.concatenate(NM)
        bate = (nmemb == sub["n_focos_acum"].to_numpy()).mean()
        np.savez(out / f"ano={ano}.npz", linha0=int(sub.index[0]), pontos=np.concatenate(P), mascara=np.concatenate(M),
                 passagens=np.concatenate(S), viz=np.concatenate(V), arestas=np.concatenate(E, axis=1), nmemb=nmemb)
        print(f"{ano}: {len(sub)} linhas, membros = n_focos_acum em {bate:.4%} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
