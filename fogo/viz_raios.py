"""H14 — escala da vizinhança: focos por setor a partir da frente em raios 0–3, 3–5 e 10–20 km, nas últimas 24 h e 7 dias
(o cache tem 0–10 km × 14 dias). Saída: cache/vizr.npy [N, 8, 6] (log1p). As-of. Uso: python -m fogo.viz_raios"""
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

from fogo.cache import LAEA, Focos, setor_de
from fogo.dados import CACHE, PACOTE

ANEIS = [(0, 3), (3, 5), (10, 20)]


def main():
    fo = pd.read_parquet(PACOTE / "data/focos", columns=["datetime", "latitude", "longitude", "satellite", "confidence",
                                                        "frp", "scan", "track", "daynight", "unidade_ao_chegar"])
    F = Focos(fo)
    idx = pd.read_parquet(CACHE / "indice.parquet")
    ed = pd.read_parquet(PACOTE / "data/evento_dia", columns=["unidade_id", "dia_operacional", "frente_lon", "frente_lat"])
    for t in (ed, idx):
        t["dia_operacional"] = pd.to_datetime(t["dia_operacional"])
    ed = idx.merge(ed, on=["unidade_id", "dia_operacional"], how="left", validate="1:1")
    fx, fy = Transformer.from_crs("EPSG:4674", LAEA, always_xy=True).transform(ed["frente_lon"].to_numpy(),
                                                                               ed["frente_lat"].to_numpy())
    out = np.zeros((len(ed), 8, 6), np.float32)
    for dia, g in ed.groupby("dia_operacional", sort=True):
        t_obs = np.datetime64(dia + pd.Timedelta(hours=3), "s")
        a = np.searchsorted(F.t, t_obs - np.timedelta64(7 * 86400, "s"), side="right")
        b = np.searchsorted(F.t, t_obs, side="right")
        jan = np.arange(a, b)
        if not len(jan):
            continue
        arv = cKDTree(np.c_[F.x[jan], F.y[jan]])
        rows = g.index.to_numpy()
        for r, v in zip(rows, arv.query_ball_point(np.c_[fx[rows], fy[rows]], 20.0)):
            ids = jan[v]
            if not len(ids):
                continue
            dx, dy = F.x[ids] - fx[r], F.y[ids] - fy[r]
            dist = np.hypot(dx, dy)
            sec = setor_de(dx, dy)
            rec = (t_obs - F.t[ids]) <= np.timedelta64(86400, "s")
            for j, (lo, hi) in enumerate(ANEIS):
                m = (dist > lo) & (dist <= hi)
                np.add.at(out[r, :, 2 * j], sec[m & rec], 1.0)
                np.add.at(out[r, :, 2 * j + 1], sec[m], 1.0)
    np.save(CACHE / "vizr.npy", np.log1p(out))
    print("ok", np.log1p(out).mean((0, 1)).round(3))


if __name__ == "__main__":
    main()
