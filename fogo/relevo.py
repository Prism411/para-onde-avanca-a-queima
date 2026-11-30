"""Relevo em grade polar a partir da frente (A3/B3): elevação do PROTEGE (assets/elevation/elevacao.tif, EPSG:4674,
0,0025° ≈ 275 m, cobre RO). 16 direções × 8 raios (os mesmos de mapa_polar); por setor (2 direções):
0) desnível médio até 1 km (m, relativo ao centro); 1) desnível médio 1,5–4 km; 2) declividade máxima (m/km) no setor;
3) desvio-padrão da elevação no setor (rugosidade). Saída cache/relevo.npy [N, 8, 4] (só RO).
Uso: python -m fogo.relevo [caminho_do_tif]"""
import sys

import numpy as np
import pandas as pd
import rasterio

from fogo.dados import CACHE, PACOTE
from fogo.mapa_polar import ANG, RAIOS

TIF = sys.argv[1] if len(sys.argv) > 1 else "/dados/cogeo-sedam/wt-geo/assets/elevation/elevacao.tif"
r = rasterio.open(TIF)
Z = r.read(1).astype(np.float32)
T = r.transform
idx = pd.read_parquet(CACHE / "indice.parquet")
ed = pd.read_parquet(PACOTE / "data/evento_dia", columns=["unidade_id", "dia_operacional", "frente_lon", "frente_lat"])
for t in (ed, idx):
    t["dia_operacional"] = pd.to_datetime(t["dia_operacional"])
ed = idx.merge(ed, on=["unidade_id", "dia_operacional"], how="left", validate="1:1")
lon, lat = ed["frente_lon"].to_numpy(float), ed["frente_lat"].to_numpy(float)
dx = (np.sin(ANG)[:, None] * RAIOS[None, :]).ravel()
dy = (np.cos(ANG)[:, None] * RAIOS[None, :]).ravel()


def amostra(lo, la):
    c = ((lo - T.c) / T.a).astype(int)
    l = ((la - T.f) / T.e).astype(int)
    ok = (c >= 0) & (c < Z.shape[1]) & (l >= 0) & (l < Z.shape[0])
    v = np.full(lo.shape, np.nan, np.float32)
    v[ok] = Z[l[ok], c[ok]]
    return v


out = np.zeros((len(ed), 8, 4), np.float32)
B = 20000
for i0 in range(0, len(ed), B):
    lo, la = lon[i0:i0 + B, None], lat[i0:i0 + B, None]
    kx = 111.32 * np.cos(np.radians(la))
    z0 = amostra(lo[:, 0], la[:, 0])[:, None]
    zz = amostra(lo + dx[None, :] / kx, la + dy[None, :] / 110.57) - z0      # [B, 16*8]
    zz = zz.reshape(-1, len(ANG), len(RAIOS))
    rad = np.r_[RAIOS[0], np.diff(RAIOS)]
    decl = np.abs(np.diff(np.concatenate([np.zeros_like(zz[..., :1]), zz], -1), axis=-1)) / rad
    for k in range(8):
        s = zz[:, 2 * k:2 * k + 2]
        out[i0:i0 + B, k, 0] = np.nanmean(s[..., RAIOS <= 1.0], (1, 2))
        out[i0:i0 + B, k, 1] = np.nanmean(s[..., RAIOS >= 1.5], (1, 2))
        out[i0:i0 + B, k, 2] = np.nanmax(decl[:, 2 * k:2 * k + 2], (1, 2))
        out[i0:i0 + B, k, 3] = np.nanstd(s, (1, 2))
out = np.nan_to_num(out)
np.save(CACHE / "relevo.npy", out)
print(out.shape, "cobertura:", np.isfinite(lon).mean().round(3), "|média|:", np.abs(out).mean((0, 1)).round(2))
