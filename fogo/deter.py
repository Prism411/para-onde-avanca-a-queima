"""H17 — desmatamento recente (DETER, público; cópia do PROTEGE): área de alertas por setor a partir da frente, em anéis
0–3 e 3–10 km e janelas de 90 dias, 1 ano e 3 anos, só alertas com view_date <= dia − 7 (latência de publicação).
Saída: cache/deter.npy [N, 8, 6] (log1p da área em ha) e cache/deter_global.npy [N, 4]. Uso: python -m fogo.deter"""
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

from fogo.cache import LAEA, setor_de
from fogo.dados import CACHE, PACOTE, RAIZ

JANELAS = (90, 365, 1095)
ANEIS = ((0, 3), (3, 10))


def main():
    de = pd.read_csv(RAIZ / "dados" / "deter_ro.csv", parse_dates=["view_date"])
    de = de[de["classname"].str.startswith("DESMATAMENTO")].sort_values("view_date").reset_index(drop=True)
    tr = Transformer.from_crs("EPSG:4674", LAEA, always_xy=True)
    dx_, dy_ = tr.transform(de["lon"].to_numpy(), de["lat"].to_numpy())
    dt = de["view_date"].to_numpy("datetime64[D]")
    area = de["area_ha"].to_numpy(float)
    idx = pd.read_parquet(CACHE / "indice.parquet")
    ed = pd.read_parquet(PACOTE / "data/evento_dia", columns=["unidade_id", "dia_operacional", "frente_lon", "frente_lat"])
    for t in (ed, idx):
        t["dia_operacional"] = pd.to_datetime(t["dia_operacional"])
    ed = idx.merge(ed, on=["unidade_id", "dia_operacional"], how="left", validate="1:1")
    fx, fy = tr.transform(ed["frente_lon"].to_numpy(), ed["frente_lat"].to_numpy())
    out = np.zeros((len(ed), 8, 6), np.float32)
    glob = np.zeros((len(ed), 4), np.float32)
    glob[:, 2] = 10.0                                   # distância ao alerta recente mais próximo (km), teto 10
    for dia, g in ed.groupby("dia_operacional", sort=True):
        lim = np.datetime64(dia.date(), "D") - np.timedelta64(7, "D")
        a = np.searchsorted(dt, lim - np.timedelta64(JANELAS[-1], "D"), side="left")
        b = np.searchsorted(dt, lim, side="right")
        if b <= a:
            continue
        jan = np.arange(a, b)
        arv = cKDTree(np.c_[dx_[jan], dy_[jan]])
        rows = g.index.to_numpy()
        for r, v in zip(rows, arv.query_ball_point(np.c_[fx[rows], fy[rows]], 10.0)):
            ids = jan[v]
            if not len(ids):
                continue
            ddx, ddy = dx_[ids] - fx[r], dy_[ids] - fy[r]
            dist = np.hypot(ddx, ddy)
            sec = setor_de(ddx, ddy)
            idade = (lim - dt[ids]).astype(int)
            for j, jd in enumerate(JANELAS):
                for k, (lo, hi) in enumerate(ANEIS):
                    m = (idade <= jd) & (dist >= lo) & (dist < hi)
                    np.add.at(out[r, :, 2 * j + k], sec[m], area[ids][m])
            glob[r, 0] = area[ids][(idade <= 365) & (dist < 3)].sum()
            glob[r, 1] = area[ids][(idade <= 365) & (dist < 10)].sum()
            glob[r, 2] = dist[idade <= 365].min() if (idade <= 365).any() else 10.0
            glob[r, 3] = area[ids][(idade <= 90) & (dist < 10)].sum()
    np.save(CACHE / "deter.npy", np.log1p(out))
    glob[:, [0, 1, 3]] = np.log1p(glob[:, [0, 1, 3]])
    np.save(CACHE / "deter_global.npy", glob)
    print("ok; linhas com DETER < 10 km no último ano:", int((glob[:, 1] > 0).sum()), "de", len(ed))


if __name__ == "__main__":
    main()
