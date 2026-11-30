"""T56 — prior por analogia histórica (pesquisa, ideia 6): para cada unidade-dia do ano Y, a distribuição dos setores para
onde andaram as frentes que estavam a ≤ R km dali em anos ANTERIORES a Y (só linhas com direção definida, mesmo período do
ano ± 45 dias). Sem vazamento: só anos < Y. Saída cache/prior_historico.npy [N, 8, 3] = (fração por setor em 3 km,
fração em 10 km, log nº de vizinhos) — a fração é repetida como canal por setor."""
import numpy as np
from scipy.spatial import cKDTree

from fogo.dados import CACHE, carregar

d = carregar("estrito", com_cache=False)
p = d.painel
lon, lat = p["frente_lon"].to_numpy(float), p["frente_lat"].to_numpy(float)
ano = d.idx["dia_operacional"].dt.year.to_numpy()
doy = d.idx["dia_operacional"].dt.dayofyear.to_numpy()
s8 = d.y["setor8"]
ok = ~np.isnan(s8) & (s8 < 8) & np.isfinite(lon)
x = (lon - (-63.0)) * 111.32 * np.cos(np.radians(-10.5))
y = (lat - (-10.5)) * 110.57
out = np.zeros((len(p), 8, 3), np.float32)
for Y in np.unique(ano):
    fonte = np.flatnonzero(ok & (ano < Y))
    alvo = np.flatnonzero((ano == Y) & np.isfinite(lon))
    if len(fonte) == 0 or len(alvo) == 0:
        continue
    t = cKDTree(np.c_[x[fonte], y[fonte]])
    for j, R in enumerate((3.0, 10.0)):
        viz = t.query_ball_point(np.c_[x[alvo], y[alvo]], R)
        for i, lst in zip(alvo, viz):
            if not lst:
                continue
            f = fonte[np.array(lst)]
            dd = np.abs(doy[f] - doy[i])
            f = f[np.minimum(dd, 365 - dd) <= 45]
            if len(f) == 0:
                continue
            h = np.bincount(s8[f].astype(int), minlength=8).astype(np.float32)
            out[i, :, j] = (h + 0.5) / (h.sum() + 4.0)
            if j == 1:
                out[i, :, 2] = np.log1p(len(f))
    print(Y, len(alvo), flush=True)
np.save(CACHE / "prior_historico.npy", out)
print("linhas com vizinho histórico em 3 km:", float((out[:, 0, 0] > 0).mean()))
