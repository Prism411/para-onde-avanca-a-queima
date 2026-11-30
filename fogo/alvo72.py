"""Alvo de direção em 72 h: soma vetorial dos deslocamentos da frente de D, D+1 e D+2 da mesma unidade (y_desloc_*_24h; a
frente do fim de um dia é o início do seguinte). Definido quando |soma| ≥ 1 km. Saída cache/alvo72.npz: setor8 (NaN se
indefinido), az, km, n_dias (quantos dos 3 dias existem)."""
import numpy as np
import pandas as pd

from fogo.dados import CACHE, carregar

d = carregar("estrito", com_cache=False)
az, km = d.y["az"].astype(float), np.nan_to_num(d.y["desl"].astype(float))
vx = np.where(np.isfinite(az), km * np.sin(np.radians(az)), 0.0)
vy = np.where(np.isfinite(az), km * np.cos(np.radians(az)), 0.0)
t = pd.DataFrame({"u": d.idx["unidade_id"].to_numpy(), "dia": pd.to_datetime(d.idx["dia_operacional"]).to_numpy(),
                  "vx": vx, "vy": vy})
sx, sy, n = vx.copy(), vy.copy(), np.ones(len(t))
for lag in (1, 2):
    s = t[["u", "dia", "vx", "vy"]].copy()
    s["dia"] = s["dia"] - pd.Timedelta(days=lag)
    m = t[["u", "dia"]].merge(s, on=["u", "dia"], how="left")
    sx += m["vx"].fillna(0).to_numpy()
    sy += m["vy"].fillna(0).to_numpy()
    n += m["vx"].notna().to_numpy()
k72 = np.hypot(sx, sy)
a72 = np.degrees(np.arctan2(sx, sy)) % 360
s72 = np.where(k72 >= 1.0, np.round(a72 / 45) % 8, np.nan)
np.savez(CACHE / "alvo72.npz", setor8=s72.astype(np.float32), az=a72.astype(np.float32), km=k72.astype(np.float32), n_dias=n)
va = d.aval_ok & (d.split == "validacao") & (d.y["toque24"] == 1)
print("validação: direção 72 h definida em", round(float(np.isfinite(s72[va]).mean()), 3), "| 24 h:",
      round(float((~np.isnan(d.y['setor8'][va]) & (d.y['setor8'][va] < 8)).mean()), 3),
      "| km médio 72 h:", round(float(k72[va].mean()), 2))
