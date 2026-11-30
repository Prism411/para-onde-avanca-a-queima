"""H4 — passagens silenciosas: quantas passagens do satélite, desde o último foco da unidade até t_obs, detectaram
fogo a até R km da frente (prova de que o satélite passou e enxergou a região) sem detectar nada na unidade.
Saída: cache/silencio.npy [N, 6], na ordem do cache. Tudo as-of (focos com t <= t_obs).
Uso: python -m fogo.silencio"""
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

from fogo.cache import LAEA, Focos
from fogo.dados import CACHE, PACOTE

R = 50.0
NOMES = ["pas_silenciosas", "pas_silenciosas_24h", "pas_silenciosas_noite", "pas_silenciosas_dia",
         "h_desde_ult_passagem_regional", "pas_regionais_72h"]


def main():
    fo = pd.read_parquet(PACOTE / "data/focos", columns=["datetime", "latitude", "longitude", "satellite", "confidence",
                                                        "frp", "scan", "track", "daynight", "unidade_ao_chegar"])
    F = Focos(fo)
    idx = pd.read_parquet(CACHE / "indice.parquet")
    ed = pd.read_parquet(PACOTE / "data/evento_dia", columns=["unidade_id", "dia_operacional", "frente_lon",
                                                            "frente_lat", "horas_desde_ultimo_foco"])
    ed["dia_operacional"] = pd.to_datetime(ed["dia_operacional"])
    idx["dia_operacional"] = pd.to_datetime(idx["dia_operacional"])
    ed = idx.merge(ed, on=["unidade_id", "dia_operacional"], how="left", validate="1:1")
    tr = Transformer.from_crs("EPSG:4674", LAEA, always_xy=True)
    fx, fy = tr.transform(ed["frente_lon"].to_numpy(), ed["frente_lat"].to_numpy())
    out = np.zeros((len(ed), len(NOMES)), np.float32)
    passe = (F.t.astype("int64") // 1200) * 4 + F.sat                     # id da passagem (janela 20 min, satélite)
    for dia, g in ed.groupby("dia_operacional", sort=True):
        t_obs = np.datetime64(dia + pd.Timedelta(hours=3), "s")
        a = np.searchsorted(F.t, t_obs - np.timedelta64(72 * 3600, "s"), side="right")
        b = np.searchsorted(F.t, t_obs, side="right")
        jan = np.arange(a, b)
        if not len(jan):
            continue
        arv = cKDTree(np.c_[F.x[jan], F.y[jan]])
        rows = g.index.to_numpy()
        viz = arv.query_ball_point(np.c_[fx[rows], fy[rows]], R)
        for r, v in zip(rows, viz):
            ids = jan[v]
            ult = t_obs - np.timedelta64(int(ed["horas_desde_ultimo_foco"].iat[r] * 3600), "s")
            ids = ids[F.t[ids] > ult + np.timedelta64(1800, "s")]
            if len(ids):
                up, first = np.unique(passe[ids], return_index=True)
                tp = F.t[ids][first]
                noite = F.noite[ids][first] > 0.5
                out[r, 0] = len(up)
                out[r, 1] = (tp > t_obs - np.timedelta64(24 * 3600, "s")).sum()
                out[r, 2] = noite.sum()
                out[r, 3] = (~noite).sum()
            todos = jan[v]
            if len(todos):
                out[r, 4] = (t_obs - F.t[todos].max()).astype("timedelta64[s]").astype(float) / 3600
                out[r, 5] = len(np.unique(passe[todos]))
            else:
                out[r, 4] = 72.0
    np.save(CACHE / "silencio.npy", out)
    print(pd.DataFrame(out, columns=NOMES).describe().round(2).to_string())


if __name__ == "__main__":
    main()
