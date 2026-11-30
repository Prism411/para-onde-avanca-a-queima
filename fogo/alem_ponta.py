"""Uso do solo logo ALÉM da ponta da frente em cada setor: com a extensão até a ponta r_k (ponta.npy[..., 3], km a partir do
centro da frente), lê o mapa polar (MapBiomas, 16 dir × 8 raios) no primeiro raio > r_k + 0,25 km e no seguinte, nas 2
direções do setor. Saída cache/alem_ponta.npy [N, 8, 12] (6 grupos × 2 raios)."""
import numpy as np

from fogo.dados import CACHE
from fogo.mapa_polar import RAIOS

mapa = np.load(CACHE / "mapa_polar.npy", mmap_mode="r")           # [N, 6, 16, 8] (0..9)
pt = np.load(CACHE / "ponta.npy")
N = len(pt)
out = np.zeros((N, 8, 12), np.float32)
B = 50000
for i0 in range(0, N, B):
    M = np.asarray(mapa[i0:i0 + B], np.float32) / 9.0
    for k in range(8):
        r = np.clip(pt[i0:i0 + B, k, 3], 0, None) + 0.25
        b0 = np.minimum(np.searchsorted(RAIOS, r), len(RAIOS) - 1)
        b1 = np.minimum(b0 + 1, len(RAIOS) - 1)
        setor = M[:, :, 2 * k:2 * k + 2, :].mean(2)                  # [B, 6, 8]
        ii = np.arange(len(M))
        out[i0:i0 + B, k, :6] = setor[ii, :, b0]
        out[i0:i0 + B, k, 6:] = setor[ii, :, b1]
np.save(CACHE / "alem_ponta.npy", out)
print(out.shape, out.mean((0, 1)).round(3))
