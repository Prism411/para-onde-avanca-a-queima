"""H24 — ESA WorldCover 10 m (2021, público, CC BY 4.0) para RO e para os arcos auxiliares (o MapBiomas público passou a
responder 403): baixa os blocos de 3° necessários e amostra a mesma grade polar do mapa (16 direções × 8 raios), 6 grupos.
Uso: python -m fogo.worldcover baixar | amostrar"""
import subprocess
import sys

import numpy as np
import pandas as pd
import rasterio

from fogo.dados import CACHE, PACOTE, RAIZ
from fogo.mapa_polar import ANG, RAIOS

DIR = RAIZ / "dados" / "worldcover"
URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif"
GRUPOS = {0: (10,), 1: (20, 90, 95), 2: (30,), 3: (40,), 4: (50, 60, 70, 100), 5: (80,)}   # árvore, arbusto/úmido, campo, cultivo, construído/solo, água


def nome(la, lo):
    return f"{'S' if la < 0 else 'N'}{abs(la):02d}{'W' if lo < 0 else 'E'}{abs(lo):03d}"


def conjuntos():
    """(nome do cache, lon, lat) de cada conjunto: FOGO-RO e auxiliares."""
    out = []
    idx = pd.read_parquet(CACHE / "indice.parquet")
    ed = pd.read_parquet(PACOTE / "data/evento_dia", columns=["unidade_id", "dia_operacional", "frente_lon", "frente_lat"])
    for t in (ed, idx):
        t["dia_operacional"] = pd.to_datetime(t["dia_operacional"])
    ed = idx.merge(ed, on=["unidade_id", "dia_operacional"], how="left")
    out.append((CACHE, ed["frente_lon"].to_numpy(), ed["frente_lat"].to_numpy()))
    import os
    for aux in os.environ.get("WC_AUX", "arco,leste").split(","):
        c = RAIZ / f"cache_{aux}"
        ix = pd.read_parquet(c / "indice.parquet")
        nu = pd.read_parquet(RAIZ / "dados" / aux / "pacote/data/evento_dia", columns=["unidade_id", "dia_operacional", "frente_lon", "frente_lat"])
        for t in (ix, nu):
            t["dia_operacional"] = pd.to_datetime(t["dia_operacional"])
        nu = ix.merge(nu, on=["unidade_id", "dia_operacional"], how="left")
        out.append((c, nu["frente_lon"].to_numpy(), nu["frente_lat"].to_numpy()))
    return out


def baixar():
    DIR.mkdir(parents=True, exist_ok=True)
    blocos = set()
    for _, lo, la in conjuntos():
        for dla in (-0.05, 0.05):
            for dlo in (-0.05, 0.05):
                blocos |= set(zip((np.floor((la + dla) / 3) * 3).astype(int), (np.floor((lo + dlo) / 3) * 3).astype(int)))
    for la, lo in sorted(blocos):
        alvo = DIR / f"{nome(la, lo)}.tif"
        if not alvo.exists():
            subprocess.run(["curl", "-s", "-f", "-o", str(alvo), URL.format(nome(la, lo))])
    print(len(blocos), "blocos")


def amostrar():
    lut = np.full(256, 255, np.uint8)
    for g, cods in GRUPOS.items():
        lut[list(cods)] = g
    dx = (np.sin(ANG)[:, None] * RAIOS[None, :]).ravel()
    dy = (np.cos(ANG)[:, None] * RAIOS[None, :]).ravel()
    import os
    so = os.environ.get("WC_SO")                      # amostrar só um conjunto (nome do cache)
    for cache, lon, lat in conjuntos():
        if so and cache.name != so:
            continue
        out = np.zeros((len(lon), 6, 16, 8), np.uint8)
        la = lat[:, None] + dy[None, :] / 110.574
        lo = lon[:, None] + dx[None, :] / (111.320 * np.cos(np.radians(lat))[:, None])
        bla, blo = (np.floor(la / 3) * 3).astype(int), (np.floor(lo / 3) * 3).astype(int)
        cont = np.zeros((len(lon), 6, 128), np.uint8)
        for (b1, b2) in set(zip(bla.ravel(), blo.ravel())):
            arq = DIR / f"{nome(b1, b2)}.tif"
            if not arq.exists():
                continue
            m = (bla == b1) & (blo == b2)
            ii, jj = np.nonzero(m)
            with rasterio.open(arq) as s:
                img = s.read(1)
                T = s.transform
            for di in (-3, 0, 3):                      # janela ~90 m (passos de 30 m sobre 10 m)
                for dj in (-3, 0, 3):
                    li = np.clip(((la[ii, jj] - T.f) / T.e).astype(np.int64) + di, 0, img.shape[0] - 1)
                    cj = np.clip(((lo[ii, jj] - T.c) / T.a).astype(np.int64) + dj, 0, img.shape[1] - 1)
                    g = lut[img[li, cj]]
                    for k in range(6):
                        np.add.at(cont, (ii, k, jj), (g == k).astype(np.uint8))
            del img
        out[:] = cont.reshape(len(lon), 6, 16, 8)
        np.save(cache / "wc_polar.npy", out)
        print(cache.name, out.shape, (out.astype(float) / 9).mean((0, 2, 3)).round(3), flush=True)


if __name__ == "__main__":
    {"baixar": baixar, "amostrar": amostrar}[sys.argv[1]]()
