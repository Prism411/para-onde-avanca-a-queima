"""H5 — cicatriz recente: focos por setor (a partir da frente) a <= 5 km, em janelas antigas (14–30, 30–90, 90–365 dias
antes de t_obs), além do que a série 8×14 da vizinhança já cobre. Saída: cache/historico.npy [N, 8, 6] (contagem log1p
em 3 janelas × 2 raios: 0–2 km e 2–5 km). As-of. Uso: python -m fogo.historico"""
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

from fogo.cache import LAEA, Focos, setor_de
from fogo.dados import CACHE, PACOTE

JANELAS = [(14, 30), (30, 90), (90, 365)]


def main():
    fo = pd.read_parquet(PACOTE / "data/focos", columns=["datetime", "latitude", "longitude", "satellite", "confidence",
                                                        "frp", "scan", "track", "daynight", "unidade_ao_chegar"])
    F = Focos(fo)
    idx = pd.read_parquet(CACHE / "indice.parquet")
    ed = pd.read_parquet(PACOTE / "data/evento_dia", columns=["unidade_id", "dia_operacional", "frente_lon", "frente_lat"])
    ed["dia_operacional"] = pd.to_datetime(ed["dia_operacional"])
    idx["dia_operacional"] = pd.to_datetime(idx["dia_operacional"])
    ed = idx.merge(ed, on=["unidade_id", "dia_operacional"], how="left", validate="1:1")
    tr = Transformer.from_crs("EPSG:4674", LAEA, always_xy=True)
    fx, fy = tr.transform(ed["frente_lon"].to_numpy(), ed["frente_lat"].to_numpy())
    out = np.zeros((len(ed), 8, 6), np.float32)
    for dia, g in ed.groupby("dia_operacional", sort=True):
        t_obs = np.datetime64(dia + pd.Timedelta(hours=3), "s")
        a = np.searchsorted(F.t, t_obs - np.timedelta64(365 * 86400, "s"), side="right")
        b = np.searchsorted(F.t, t_obs - np.timedelta64(14 * 86400, "s"), side="right")
        jan = np.arange(a, b)
        if not len(jan):
            continue
        arv = cKDTree(np.c_[F.x[jan], F.y[jan]])
        rows = g.index.to_numpy()
        for r, v in zip(rows, arv.query_ball_point(np.c_[fx[rows], fy[rows]], 5.0)):
            ids = jan[v]
            if not len(ids):
                continue
            dx, dy = F.x[ids] - fx[r], F.y[ids] - fy[r]
            sec = setor_de(dx, dy)
            perto = np.hypot(dx, dy) <= 2.0
            idade = (t_obs - F.t[ids]).astype("timedelta64[s]").astype(float) / 86400
            for j, (lo, hi) in enumerate(JANELAS):
                m = (idade > lo) & (idade <= hi)
                np.add.at(out[r, :, 2 * j], sec[m & perto], 1.0)
                np.add.at(out[r, :, 2 * j + 1], sec[m & ~perto], 1.0)
    out = np.log1p(out)
    np.save(CACHE / "historico.npy", out)
    print("ok", out.mean((0, 1)).round(3))


if __name__ == "__main__":
    main()
