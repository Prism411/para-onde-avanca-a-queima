"""T35 — água (rios/lagos: MapBiomas 33, aquicultura 31) e área urbana/infra (24) separadas do grupo 'não combustível',
na mesma grade polar do mapa (ano D−1). Por setor: fração de água até 1 km, de 1,5 a 4 km, distância (km) da primeira
célula com água no setor; e fração urbana. Saída cache/agua_setor.npy [N, 8, 4]."""
import numpy as np
import pandas as pd
import rasterio

from fogo.dados import CACHE, PACOTE, RAIZ
from fogo.mapa_polar import ANG, NDIR, RAIOS

idx = pd.read_parquet(CACHE / "indice.parquet")
ed = pd.read_parquet(PACOTE / "data/evento_dia", columns=["unidade_id", "dia_operacional", "frente_lon", "frente_lat"])
for t in (ed, idx):
    t["dia_operacional"] = pd.to_datetime(t["dia_operacional"])
ed = idx.merge(ed, on=["unidade_id", "dia_operacional"], how="left", validate="1:1")
ano_mapa = np.clip(ed["dia_operacional"].dt.year.to_numpy() - 1, 2019, 2025)
lon, lat = ed["frente_lon"].to_numpy(), ed["frente_lat"].to_numpy()
dx = (np.sin(ANG)[:, None] * RAIOS[None, :]).ravel()
dy = (np.cos(ANG)[:, None] * RAIOS[None, :]).ravel()
out = np.zeros((len(ed), 8, 4), np.float32)
for ano in range(2019, 2026):
    rows = np.flatnonzero(ano_mapa == ano)
    if not len(rows):
        continue
    with rasterio.open(RAIZ / "dados" / "mapbiomas" / f"mapbiomas_v11_dom_{ano}.tif") as src:
        img, T = src.read(1), src.transform
    H, W = img.shape
    for i0 in range(0, len(rows), 20000):
        r = rows[i0:i0 + 20000]
        la = lat[r][:, None] + dy[None, :] / 110.574
        lo = lon[r][:, None] + dx[None, :] / (111.320 * np.cos(np.radians(lat[r]))[:, None])
        col, lin = ((lo - T.c) / T.a).astype(np.int64), ((la - T.f) / T.e).astype(np.int64)
        ag = np.zeros((len(r), NDIR * len(RAIOS)), np.float32)
        ur = np.zeros_like(ag)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                v = img[np.clip(lin + di, 0, H - 1), np.clip(col + dj, 0, W - 1)]
                ag += np.isin(v, (31, 33))
                ur += (v == 24)
        ag = (ag / 9).reshape(len(r), NDIR, len(RAIOS))
        ur = (ur / 9).reshape(len(r), NDIR, len(RAIOS))
        for k in range(8):
            a = ag[:, 2 * k:2 * k + 2]
            out[r, k, 0] = a[..., RAIOS <= 1.0].mean((1, 2))
            out[r, k, 1] = a[..., RAIOS >= 1.5].mean((1, 2))
            tem = (a.max(1) > 0.2)
            out[r, k, 2] = np.where(tem.any(1), RAIOS[np.argmax(tem, 1)], 6.0)
            out[r, k, 3] = ur[:, 2 * k:2 * k + 2].mean((1, 2))
    print(ano, len(rows), flush=True)
np.save(CACHE / "agua_setor.npy", out)
print(out.shape, "média:", out.mean((0, 1)).round(3), "| linhas com água a ≤ 4 km:", (out[:, :, 2] < 6).any(1).mean().round(3))
