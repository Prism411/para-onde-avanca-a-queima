"""Memória de direção da própria unidade (as-of t_obs): deslocamento da frente nas 24 h de D−1 e D−2 (= desloc_frente_24h
das linhas D−1 e D−2 da mesma unidade), projetado em cada setor; mais a soma vetorial dos 3 dias e a consistência
(|soma| / soma dos módulos). Saída cache/memoria_direcao.npy [N, 8, 5]."""
import numpy as np
import pandas as pd

from fogo.dados import CACHE, carregar

d = carregar("estrito", com_cache=False)
p = d.painel
km = np.nan_to_num(p["desloc_frente_24h_km"].to_numpy(float))
vx = km * np.nan_to_num(p["desloc_frente_24h_az_sin"].to_numpy(float))
vy = km * np.nan_to_num(p["desloc_frente_24h_az_cos"].to_numpy(float))
t = pd.DataFrame({"u": d.idx["unidade_id"].to_numpy(), "dia": pd.to_datetime(d.idx["dia_operacional"]).to_numpy(),
                  "vx": vx, "vy": vy, "km": km})
th = np.radians(np.arange(8) * 45.0)
S, C = np.sin(th), np.cos(th)
cols = []
for lag in (1, 2):
    s = t[["u", "dia", "vx", "vy", "km"]].copy()
    s["dia"] = s["dia"] + pd.Timedelta(days=lag)
    m = t[["u", "dia"]].merge(s, on=["u", "dia"], how="left")
    cols.append(m[["vx", "vy", "km"]].fillna(0).to_numpy())
lx, ly = cols[0][:, 0], cols[0][:, 1]
mx, my = cols[1][:, 0], cols[1][:, 1]
sx, sy = vx + lx + mx, vy + ly + my
cons = np.hypot(sx, sy) / (km + cols[0][:, 2] + cols[1][:, 2] + 1e-6)
out = np.stack([lx[:, None] * S + ly[:, None] * C, mx[:, None] * S + my[:, None] * C, sx[:, None] * S + sy[:, None] * C,
                np.repeat(cons[:, None], 8, 1), np.repeat(np.hypot(sx, sy)[:, None], 8, 1)], -1).astype(np.float32)
np.save(CACHE / "memoria_direcao.npy", out)
print(out.shape, "com D−1:", (cols[0][:, 2] > 0).mean().round(3), "com D−2:", (cols[1][:, 2] > 0).mean().round(3))
