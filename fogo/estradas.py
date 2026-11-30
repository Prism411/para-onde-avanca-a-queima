"""T47 — estradas (OpenStreetMap, extrato Geofabrik 'norte'): rasteriza as vias de RO numa grade de 0,001° (~110 m) e amostra
na grade polar do mapa (16 dir × 8 raios, janela 3×3). Por setor: fração de células com via até 1 km e de 1,5 a 4 km,
distância (km) da primeira célula com via, e fração de vias 'principais' (trunk/primary/secondary/tertiary).
Saída cache/estradas.npy [N, 8, 4]. Uso: python -m fogo.estradas dados/osm/norte-latest.osm.pbf"""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio import features
from rasterio.transform import from_origin

from fogo.dados import CACHE, PACOTE
from fogo.mapa_polar import ANG, NDIR, RAIOS

PBF = sys.argv[1] if len(sys.argv) > 1 else "dados/osm/norte-latest.osm.pbf"
BB = (-67.2, -14.2, -59.0, -7.4)
RES = 0.001
g = gpd.read_file(PBF, layer="lines", bbox=BB, columns=["highway"], engine="pyogrio")
g = g[g["highway"].notna()]
princ = g["highway"].isin(["motorway", "trunk", "primary", "secondary", "tertiary"])
print("vias:", len(g), "principais:", int(princ.sum()), flush=True)
W, H = int((BB[2] - BB[0]) / RES), int((BB[3] - BB[1]) / RES)
T = from_origin(BB[0], BB[3], RES, RES)
R = np.zeros((H, W), np.uint8)
R |= features.rasterize(((geom, 1) for geom in g.geometry), out_shape=(H, W), transform=T, all_touched=True, dtype=np.uint8)
R |= features.rasterize(((geom, 2) for geom in g.geometry[princ]), out_shape=(H, W), transform=T, all_touched=True,
                        dtype=np.uint8)
print("células com via:", round(float((R > 0).mean()), 4), flush=True)
idx = pd.read_parquet(CACHE / "indice.parquet")
ed = pd.read_parquet(PACOTE / "data/evento_dia", columns=["unidade_id", "dia_operacional", "frente_lon", "frente_lat"])
for t in (ed, idx):
    t["dia_operacional"] = pd.to_datetime(t["dia_operacional"])
ed = idx.merge(ed, on=["unidade_id", "dia_operacional"], how="left", validate="1:1")
lon, lat = ed["frente_lon"].to_numpy(), ed["frente_lat"].to_numpy()
dx = (np.sin(ANG)[:, None] * RAIOS[None, :]).ravel()
dy = (np.cos(ANG)[:, None] * RAIOS[None, :]).ravel()
out = np.zeros((len(ed), 8, 4), np.float32)
for i0 in range(0, len(ed), 20000):
    sl = slice(i0, i0 + 20000)
    la = lat[sl][:, None] + dy[None, :] / 110.574
    lo = lon[sl][:, None] + dx[None, :] / (111.320 * np.cos(np.radians(lat[sl]))[:, None])
    col, lin = ((lo - BB[0]) / RES).astype(np.int64), ((BB[3] - la) / RES).astype(np.int64)
    via = np.zeros(col.shape, np.float32)
    pr = np.zeros(col.shape, np.float32)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            v = R[np.clip(lin + di, 0, H - 1), np.clip(col + dj, 0, W - 1)]
            via += v > 0
            pr += (v & 2) > 0
    via = (via / 9).reshape(-1, NDIR, len(RAIOS))
    pr = (pr / 9).reshape(-1, NDIR, len(RAIOS))
    for k in range(8):
        a = via[:, 2 * k:2 * k + 2]
        out[sl, k, 0] = a[..., RAIOS <= 1.0].mean((1, 2))
        out[sl, k, 1] = a[..., RAIOS >= 1.5].mean((1, 2))
        tem = a.max(1) > 0
        out[sl, k, 2] = np.where(tem.any(1), RAIOS[np.argmax(tem, 1)], 6.0)
        out[sl, k, 3] = pr[:, 2 * k:2 * k + 2].mean((1, 2))
np.save(CACHE / "estradas.npy", out)
print(out.shape, "média:", out.mean((0, 1)).round(3))
