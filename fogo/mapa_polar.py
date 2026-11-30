"""H18 — mapa fino em volta da frente: MapBiomas 30 m (ano D−1, como no pacote) amostrado numa grade polar de 16 direções ×
8 raios (0,25–4 km) a partir de C_frente, 6 grupos de classe, fração numa janela 3×3 pixels. Direção a: azimute
(a − 0,5)·22,5° (0 = norte, horário), então o setor k = direções {2k, 2k+1}.
Saída: cache/mapa_polar.npy [N, 6, 16, 8] uint8 (fração × 9 → 0..9). Uso: python -m fogo.mapa_polar"""
import numpy as np
import pandas as pd
import rasterio

from fogo.dados import CACHE, PACOTE, RAIZ

import os
FINA = os.environ.get("MAPA_FINO") == "1"              # grade 32 direções × 12 raios até 6 km
RAIOS = (np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.5, 6.0]) if FINA
         else np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]))
NDIR = 32 if FINA else 16
ANG = np.radians((np.arange(NDIR) - 0.5) * (360.0 / NDIR))
GRUPOS = {0: (3, 5, 6, 49), 1: (4, 11, 12, 13, 32, 50), 2: (15,), 3: (9, 18, 19, 20, 35, 36, 39, 40, 41, 46, 47, 48, 62),
          4: (21,), 5: (22, 23, 24, 25, 26, 27, 29, 30, 31, 33, 68, 72, 75)}


def main():
    import sys
    defas = int(sys.argv[1]) if len(sys.argv) > 1 else 1     # 1 = ano D−1 (padrão); 2 = ano D−2 (para a mudança)
    lut = np.full(256, 255, np.uint8)
    for g, cods in GRUPOS.items():
        lut[list(cods)] = g
    idx = pd.read_parquet(CACHE / "indice.parquet")
    ed = pd.read_parquet(PACOTE / "data/evento_dia", columns=["unidade_id", "dia_operacional", "frente_lon", "frente_lat"])
    for t in (ed, idx):
        t["dia_operacional"] = pd.to_datetime(t["dia_operacional"])
    ed = idx.merge(ed, on=["unidade_id", "dia_operacional"], how="left", validate="1:1")
    ano_mapa = np.clip(ed["dia_operacional"].dt.year.to_numpy() - defas, 2019, 2025)
    lon, lat = ed["frente_lon"].to_numpy(), ed["frente_lat"].to_numpy()
    out = np.zeros((len(ed), 6, NDIR, len(RAIOS)), np.uint8)
    # deslocamentos dos pontos polares (km) e da janela 3×3
    dx = (np.sin(ANG)[:, None] * RAIOS[None, :]).ravel()      # leste
    dy = (np.cos(ANG)[:, None] * RAIOS[None, :]).ravel()      # norte
    for ano in range(2019, 2026):
        rows = np.flatnonzero(ano_mapa == ano)
        if not len(rows):
            continue
        with rasterio.open(RAIZ / "dados" / "mapbiomas" / f"mapbiomas_v11_dom_{ano}.tif") as src:
            img = src.read(1)
            T = src.transform
        H, W = img.shape
        for i0 in range(0, len(rows), 20000):
            r = rows[i0:i0 + 20000]
            la = lat[r][:, None] + dy[None, :] / 110.574
            lo = lon[r][:, None] + dx[None, :] / (111.320 * np.cos(np.radians(lat[r]))[:, None])
            col = ((lo - T.c) / T.a).astype(np.int64)
            lin = ((la - T.f) / T.e).astype(np.int64)
            cont = np.zeros((len(r), 6, NDIR * len(RAIOS)), np.uint8)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    li, cj = np.clip(lin + di, 0, H - 1), np.clip(col + dj, 0, W - 1)
                    g = lut[img[li, cj]]
                    for k in range(6):
                        cont[:, k, :] += (g == k)
            out[r] = cont.reshape(len(r), 6, NDIR, len(RAIOS))
        print(ano, len(rows), flush=True)
    nome = ("mapa_polar" if defas == 1 else f"mapa_polar_d{defas}") + ("_fino" if FINA else "")
    np.save(CACHE / f"{nome}.npy", out)
    print("ok", out.shape, "fração média por grupo:", (out.astype(float) / 9).mean((0, 2, 3)).round(3))


if __name__ == "__main__":
    main()
