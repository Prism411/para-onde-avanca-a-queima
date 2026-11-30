"""T61 — Sentinel-2 por setor (teste de viabilidade, só 2024; roda no Nitro). Para cada unidade-dia da validação 2024 com
direção definida: NDVI e NBR da cena L2A limpa mais recente ANTERIOR ao dia (até 20 dias), amostrados na grade polar
(16 dir × 8 raios) e resumidos por setor (perto ≤ 1 km, longe 1,5–4 km). Leitura reduzida (~80 m) por quadrícula×data.
Saída cache/s2_setor_2024.npz: linhas, X [n, 8, 4] (ndvi perto, ndvi longe, nbr perto, nbr longe), idade_dias [n]."""
import json
import urllib.request
from datetime import timedelta

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as wtransform

from fogo.dados import CACHE, carregar

RAIOS = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
ANG = np.radians((np.arange(16) - 0.5) * 22.5)
dx = (np.sin(ANG)[:, None] * RAIOS[None, :]).ravel()
dy = (np.cos(ANG)[:, None] * RAIOS[None, :]).ravel()

d = carregar("estrito", com_cache=False)
s8 = d.y["setor8"]
import os
SPLIT, ANO = os.environ.get("S2_SPLIT", "validacao"), os.environ.get("S2_ANO", "2024")
li = np.flatnonzero(d.aval_ok & (d.split == SPLIT) & (d.y["toque24"] == 1) & ~np.isnan(s8) & (s8 < 8))
lon = d.painel["frente_lon"].to_numpy(float)[li]
lat = d.painel["frente_lat"].to_numpy(float)[li]
dia = pd.to_datetime(d.idx["dia_operacional"].to_numpy()[li])
print("linhas:", len(li), flush=True)


def busca(ini, fim):
    out, prox = [], None
    corpo = {"collections": ["sentinel-2-l2a"], "bbox": [-66.9, -13.8, -59.7, -7.9],
             "datetime": f"{ini}T00:00:00Z/{fim}T23:59:59Z", "limit": 200, "query": {"eo:cloud_cover": {"lt": 40}}}
    while True:
        req = urllib.request.Request(prox or "https://earth-search.aws.element84.com/v1/search", data=json.dumps(corpo).encode(),
                                     headers={"Content-Type": "application/json", "User-Agent": "fogo-ro-preditor/1.0"})
        j = json.load(urllib.request.urlopen(req, timeout=120))
        out += j.get("features", [])
        nx = [l for l in j.get("links", []) if l.get("rel") == "next"]
        if not nx:
            return out
        corpo = nx[0].get("body", corpo)
        prox = nx[0]["href"]


cenas = busca(f"{ANO}-05-15", f"{ANO}-11-15")
cenas.sort(key=lambda f: f["properties"]["datetime"])
print("cenas:", len(cenas), flush=True)
X = np.full((len(li), 8, 4), np.nan, np.float32)
idade = np.full(len(li), np.nan, np.float32)
FAT = 8                                   # 10 m -> 80 m
for c, f in enumerate(cenas):
    t = pd.Timestamp(f["properties"]["datetime"]).tz_localize(None)
    a = f["assets"]
    try:
        with rasterio.open(a["red"]["href"]) as r:
            H, W = r.height // FAT, r.width // FAT
            red = r.read(1, out_shape=(H, W)).astype(np.float32)
            T = r.transform * r.transform.scale(r.width / W, r.height / H)
            crs = r.crs
            b = r.bounds
        with rasterio.open(a["nir"]["href"]) as r:
            nir = r.read(1, out_shape=(H, W)).astype(np.float32)
        with rasterio.open(a["swir22"]["href"]) as r:
            sw = r.read(1, out_shape=(H, W)).astype(np.float32)
        with rasterio.open(a["scl"]["href"]) as r:
            scl = r.read(1, out_shape=(H, W))
    except Exception as e:
        print("falha", f["id"], e, flush=True)
        continue
    limpo = np.isin(scl, [4, 5, 6, 7, 11])                        # vegetação, solo, água, sem classe, neve(raro)
    ndvi = np.where(limpo, (nir - red) / (nir + red + 1e-6), np.nan)
    nbr = np.where(limpo, (nir - sw) / (nir + sw + 1e-6), np.nan)
    # linhas cujo dia vem DEPOIS da cena (até 20 dias) e cuja frente cai na quadrícula
    alvo = np.flatnonzero((dia > t) & (dia <= t + timedelta(days=20)))
    if not len(alvo):
        continue
    la = lat[alvo][:, None] + dy[None, :] / 110.574
    lo = lon[alvo][:, None] + dx[None, :] / (111.320 * np.cos(np.radians(lat[alvo]))[:, None])
    xs, ys = wtransform("EPSG:4326", crs, lo.ravel().tolist(), la.ravel().tolist())
    col = ((np.array(xs) - T.c) / T.a).astype(int).reshape(lo.shape)
    lin = ((np.array(ys) - T.f) / T.e).astype(int).reshape(lo.shape)
    dentro = (col >= 0) & (col < W) & (lin >= 0) & (lin < H)
    ok_l = dentro.mean(1) > 0.8
    for k_i, i in enumerate(alvo):
        if not ok_l[k_i] or (np.isfinite(idade[i]) and idade[i] <= (dia[i] - t).days):
            continue                                              # já tem cena mais recente
        cc, ll = np.clip(col[k_i], 0, W - 1), np.clip(lin[k_i], 0, H - 1)
        v1 = ndvi[ll, cc].reshape(16, 8)
        v2 = nbr[ll, cc].reshape(16, 8)
        if np.isnan(v1).mean() > 0.5:
            continue
        for s in range(8):
            X[i, s] = [np.nanmean(v1[2 * s:2 * s + 2, RAIOS <= 1]), np.nanmean(v1[2 * s:2 * s + 2, RAIOS >= 1.5]),
                       np.nanmean(v2[2 * s:2 * s + 2, RAIOS <= 1]), np.nanmean(v2[2 * s:2 * s + 2, RAIOS >= 1.5])]
        idade[i] = (dia[i] - t).days
    if c % 20 == 0:
        print(c, f["id"], "linhas com valor:", int(np.isfinite(idade).sum()), flush=True)
np.savez(CACHE / f"s2_setor_{ANO}.npz", linhas=li, X=X, idade=idade)
print("pronto: linhas com S2:", int(np.isfinite(idade).sum()), "de", len(li))
