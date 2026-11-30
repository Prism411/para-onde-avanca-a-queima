"""H22 — limites de imóvel (CAR estadual; uso interno, sem identificadores): imóveis rasterizados na grade 30 m do MapBiomas
(id sequencial anônimo) e amostrados na mesma grade polar do mapa (16 direções × 8 raios, janela 3×3). Canais: mesmo imóvel
da frente; dentro de algum imóvel; imóvel vizinho (fronteira atravessada). CAR vigente em 2026-10 → feature retrospectiva
(declarar). Saída: cache/car_polar.npy [N, 3, 16, 8] uint8 (0..9). Uso: python -m fogo.car_polar"""
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import rasterize

from fogo.dados import CACHE, PACOTE, RAIZ
from fogo.mapa_polar import ANG, RAIOS


def main():
    with rasterio.open(RAIZ / "dados" / "mapbiomas" / "mapbiomas_v11_dom_2023.tif") as src:
        T, H, W = src.transform, src.height, src.width
    car = pd.read_csv(RAIZ / "dados" / "car_geom.csv")
    geoms = shapely.from_wkb(car["wkb"].map(bytes.fromhex).to_list())
    print("rasterizando", len(geoms), "imóveis em", H, "x", W, flush=True)
    ids = rasterize(((g, int(n)) for g, n in zip(geoms, car["n"]) if g is not None and not g.is_empty),
                    out_shape=(H, W), transform=T, fill=0, dtype="int32")
    idx = pd.read_parquet(CACHE / "indice.parquet")
    ed = pd.read_parquet(PACOTE / "data/evento_dia", columns=["unidade_id", "dia_operacional", "frente_lon", "frente_lat"])
    for t in (ed, idx):
        t["dia_operacional"] = pd.to_datetime(t["dia_operacional"])
    ed = idx.merge(ed, on=["unidade_id", "dia_operacional"], how="left", validate="1:1")
    lon, lat = ed["frente_lon"].to_numpy(), ed["frente_lat"].to_numpy()
    dx = (np.sin(ANG)[:, None] * RAIOS[None, :]).ravel()
    dy = (np.cos(ANG)[:, None] * RAIOS[None, :]).ravel()
    out = np.zeros((len(ed), 3, 128), np.uint8)
    c_lin = np.clip(((lat - T.f) / T.e).astype(np.int64), 0, H - 1)
    c_col = np.clip(((lon - T.c) / T.a).astype(np.int64), 0, W - 1)
    centro = ids[c_lin, c_col]
    for i0 in range(0, len(ed), 20000):
        r = np.arange(i0, min(i0 + 20000, len(ed)))
        la = lat[r][:, None] + dy[None, :] / 110.574
        lo = lon[r][:, None] + dx[None, :] / (111.320 * np.cos(np.radians(lat[r]))[:, None])
        col = ((lo - T.c) / T.a).astype(np.int64)
        lin = ((la - T.f) / T.e).astype(np.int64)
        c = centro[r][:, None]
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                v = ids[np.clip(lin + di, 0, H - 1), np.clip(col + dj, 0, W - 1)]
                out[r, 0] += ((v == c) & (c != 0))
                out[r, 1] += (v != 0)
                out[r, 2] += ((v != 0) & (c != 0) & (v != c))
    np.save(CACHE / "car_polar.npy", out.reshape(len(ed), 3, 16, 8))
    print("ok; frente dentro de imóvel:", round(float((centro != 0).mean()), 3))


if __name__ == "__main__":
    main()
