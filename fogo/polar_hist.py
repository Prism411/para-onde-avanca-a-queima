"""H19 — histórico em grade polar (a mesma do mapa: 16 direções × 8 anéis até 4 km a partir de C_frente):
canais = focos (todos, inclusive membros) com idade em (0,7], (7,30], (30,365] dias e área DETER (desmatamento) do último
ano (view_date <= dia − 7). Contagens em log1p. Saída: cache/polar_hist.npy [N, 4, 16, 8] float16. As-of.
Uso: python -m fogo.polar_hist"""
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

from fogo.cache import LAEA, Focos
from fogo.dados import CACHE, PACOTE, RAIZ

BORDAS = np.array([0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])


def binar(dx, dy):
    """(direção 0..15, anel 0..7) com direção a centrada em (a − 0,5)·22,5°... i.e. a = floor((az + 11,25)/22,5) + ... """
    az = np.degrees(np.arctan2(dx, dy)) % 360
    a = (np.floor((az + 22.5) / 22.5).astype(int)) % 16       # direção a cobre [(a−1)·22,5; a·22,5) = centro (a−0,5)·22,5
    r = np.hypot(dx, dy)
    k = np.searchsorted(BORDAS, r, side="right") - 1
    return a, k


def main():
    fo = pd.read_parquet(PACOTE / "data/focos", columns=["datetime", "latitude", "longitude", "satellite", "confidence",
                                                        "frp", "scan", "track", "daynight", "unidade_ao_chegar"])
    F = Focos(fo)
    de = pd.read_csv(RAIZ / "dados" / "deter_ro.csv", parse_dates=["view_date"])
    de = de[de["classname"].str.startswith("DESMATAMENTO")].sort_values("view_date").reset_index(drop=True)
    tr = Transformer.from_crs("EPSG:4674", LAEA, always_xy=True)
    ddx, ddy = tr.transform(de["lon"].to_numpy(), de["lat"].to_numpy())
    ddt = de["view_date"].to_numpy("datetime64[D]")
    darea = de["area_ha"].to_numpy(float)
    idx = pd.read_parquet(CACHE / "indice.parquet")
    ed = pd.read_parquet(PACOTE / "data/evento_dia", columns=["unidade_id", "dia_operacional", "frente_lon", "frente_lat"])
    for t in (ed, idx):
        t["dia_operacional"] = pd.to_datetime(t["dia_operacional"])
    ed = idx.merge(ed, on=["unidade_id", "dia_operacional"], how="left", validate="1:1")
    fx, fy = tr.transform(ed["frente_lon"].to_numpy(), ed["frente_lat"].to_numpy())
    out = np.zeros((len(ed), 4, 16, 8), np.float32)
    for dia, g in ed.groupby("dia_operacional", sort=True):
        t_obs = np.datetime64(dia + pd.Timedelta(hours=3), "s")
        a = np.searchsorted(F.t, t_obs - np.timedelta64(365 * 86400, "s"), side="right")
        b = np.searchsorted(F.t, t_obs, side="right")
        jan = np.arange(a, b)
        rows = g.index.to_numpy()
        if len(jan):
            arv = cKDTree(np.c_[F.x[jan], F.y[jan]])
            for r, v in zip(rows, arv.query_ball_point(np.c_[fx[rows], fy[rows]], 4.0)):
                ids = jan[v]
                if not len(ids):
                    continue
                aa, kk = binar(F.x[ids] - fx[r], F.y[ids] - fy[r])
                idade = (t_obs - F.t[ids]).astype("timedelta64[s]").astype(float) / 86400
                ok = kk < 8
                for c, (lo, hi) in enumerate(((0, 7), (7, 30), (30, 365))):
                    m = ok & (idade > lo) & (idade <= hi)
                    np.add.at(out[r, c], (aa[m], kk[m]), 1.0)
        lim = np.datetime64(dia.date(), "D") - np.timedelta64(7, "D")
        a2 = np.searchsorted(ddt, lim - np.timedelta64(365, "D"), side="left")
        b2 = np.searchsorted(ddt, lim, side="right")
        if b2 > a2:
            jd = np.arange(a2, b2)
            arv = cKDTree(np.c_[ddx[jd], ddy[jd]])
            for r, v in zip(rows, arv.query_ball_point(np.c_[fx[rows], fy[rows]], 4.0)):
                ids = jd[v]
                if not len(ids):
                    continue
                aa, kk = binar(ddx[ids] - fx[r], ddy[ids] - fy[r])
                ok = kk < 8
                np.add.at(out[r, 3], (aa[ok], kk[ok]), darea[ids][ok])
    np.save(CACHE / "polar_hist.npy", np.log1p(out).astype(np.float16))
    print("ok", out.shape, (out > 0).mean((0, 2, 3)).round(3))


if __name__ == "__main__":
    main()
