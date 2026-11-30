"""H15 — reversão: por setor (a partir da frente), número de membros, idade média dos membros (dias), fração na frente
(24 h) e FRP médio, a partir da nuvem as-of do cache. Saída: cache/idade_setor.npy [N, 8, 4]."""
import numpy as np

from fogo.dados import CACHE, carregar

d = carregar("estrito")
p = d.pontos.astype(np.float32)
m = d.mascara & (p[..., 11] > 0.5)
az = np.degrees(np.arctan2(p[..., 0], p[..., 1])) % 360
sec = (((az + 22.5) % 360) // 45).astype(np.int64)
out = np.zeros((len(p), 8, 4), np.float32)
for k in range(8):
    mk = m & (sec == k)
    n = mk.sum(1)
    out[:, k, 0] = np.log1p(n)
    out[:, k, 1] = np.where(n > 0, (p[..., 2] * mk).sum(1) / np.maximum(n, 1), -1.0)
    out[:, k, 2] = np.where(n > 0, (p[..., 12] * mk).sum(1) / np.maximum(n, 1), -1.0)
    out[:, k, 3] = np.where(n > 0, (p[..., 3] * mk).sum(1) / np.maximum(n, 1), -1.0)
np.save(CACHE / "idade_setor.npy", out)
print("ok", out.mean((0, 1)).round(3))
