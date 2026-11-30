"""A4/B2 — direção do fogo nas unidades vizinhas (as-of t_obs): para cada unidade-dia, soma dos vetores de deslocamento
da frente nas últimas 24 h (desloc_frente_24h_*, conhecido em t_obs) das OUTRAS unidades do mesmo dia num raio R,
projetada no referencial de cada setor; também a componente "vindo em minha direção" (posição relativa).
Saída cache/viz_direcao.npy [N, 8, 6]: por R em (10, 30 km): proj. do fluxo vizinho, nº de vizinhos que andam, proj. da
posição dos vizinhos que andam (onde está o fogo que se move)."""
import numpy as np
from scipy.spatial import cKDTree

from fogo.dados import CACHE, carregar

d = carregar("estrito", com_cache=False)
p = d.painel
lon, lat = p["frente_lon"].to_numpy(float), p["frente_lat"].to_numpy(float)
km = np.nan_to_num(p["desloc_frente_24h_km"].to_numpy(float))
vx = km * np.nan_to_num(p["desloc_frente_24h_az_sin"].to_numpy(float))      # leste
vy = km * np.nan_to_num(p["desloc_frente_24h_az_cos"].to_numpy(float))      # norte
dia = d.idx["dia_operacional"].to_numpy()
th = np.radians(np.arange(8) * 45.0)
S, C = np.sin(th), np.cos(th)
out = np.zeros((len(p), 8, 6), np.float32)
ok_xy = np.isfinite(lon) & np.isfinite(lat)
for D in np.unique(dia):
    ii = np.flatnonzero((dia == D) & ok_xy)
    if len(ii) < 2:
        continue
    x = (lon[ii] - lon[ii].mean()) * 111.32 * np.cos(np.radians(lat[ii].mean()))
    y = (lat[ii] - lat[ii].mean()) * 110.57
    t = cKDTree(np.c_[x, y])
    for j, R in enumerate((10.0, 30.0)):
        pares = t.query_ball_point(np.c_[x, y], R)
        for a, viz in enumerate(pares):
            viz = [b for b in viz if b != a]
            if not viz:
                continue
            b = np.array(viz)
            fx, fy = vx[ii[b]].sum(), vy[ii[b]].sum()
            anda = km[ii[b]] > 0.5
            dx, dy = x[b] - x[a], y[b] - y[a]
            dist = np.hypot(dx, dy) + 0.5
            px = (dx / dist * anda).sum()
            py = (dy / dist * anda).sum()
            out[ii[a], :, 3 * j + 0] = fx * S + fy * C
            out[ii[a], :, 3 * j + 1] = anda.sum()
            out[ii[a], :, 3 * j + 2] = px * S + py * C
np.save(CACHE / "viz_direcao.npy", out)
print(out.shape, "com vizinho em 30 km:", (out[:, 0, 4] > 0).mean())
