"""Variação dos sinais de ponta: pontas a 10 % e 30 % (além dos 20 % de ponta.py), nº de focos na ponta, fração noturna e
tamanho do pixel (scan) na ponta. Saída cache/ponta2.npy [N, 8, 8]."""
import numpy as np

from fogo.dados import CACHE, carregar

d = carregar("estrito")
th = np.radians(np.arange(8) * 45.0)
out = np.zeros((len(d.pontos), 8, 8), np.float32)
B = 20000
for i0 in range(0, len(d.pontos), B):
    P = d.pontos[i0:i0 + B].astype(np.float32)
    m = d.mascara[i0:i0 + B] & (P[..., 11] > 0.5)
    m = np.where(m.any(1, keepdims=True), m, d.mascara[i0:i0 + B])
    w = m.astype(np.float32)
    n = w.sum(1) + 1e-6
    idade, noite, scan = P[..., 2], P[..., 7], P[..., 8]
    for k in range(8):
        u = P[..., 0] * np.sin(th[k]) + P[..., 1] * np.cos(th[k])
        un = np.where(m, u, np.nan)
        for j, qq in enumerate((0.9, 0.7)):
            q = np.nanquantile(un, qq, axis=1, keepdims=True)
            tip = m & (u >= q)
            nt = tip.sum(1) + 1e-6
            out[i0:i0 + B, k, 2 * j] = (idade * tip).sum(1) / nt - (idade * w).sum(1) / n
            out[i0:i0 + B, k, 2 * j + 1] = tip.sum(1) / n
        q = np.nanquantile(un, 0.8, axis=1, keepdims=True)
        tip = m & (u >= q)
        nt = tip.sum(1) + 1e-6
        out[i0:i0 + B, k, 4] = (noite * tip).sum(1) / nt
        out[i0:i0 + B, k, 5] = (scan * tip).sum(1) / nt - (scan * w).sum(1) / n
        out[i0:i0 + B, k, 6] = np.log1p(tip.sum(1))
        out[i0:i0 + B, k, 7] = np.nanmax(un, 1) - np.nanquantile(un, 0.5, axis=1)   # quanto a ponta se destaca da mediana
np.save(CACHE / "ponta2.npy", np.nan_to_num(out))
print(out.shape)
