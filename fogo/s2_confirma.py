"""T65b — confirmação registrada do Sentinel-2 recente (limite fixo de 5 dias): árvore com e sem S2 treinada em todo 2024
(validação) e avaliada UMA vez no teste 2025. Sucesso = IC 95 % do Δ acerto acima de zero. Roda no Nitro."""
import lightgbm as lgb
import numpy as np

import fogo.lgbm as L
from fogo.dados import CACHE, carregar, feats_feitas_a_mao
from fogo.lgbm_rel import montar
from fogo.metricas import metricas_b

MAXI = 5.0
d = carregar("estrito")
H = feats_feitas_a_mao(d)
s8 = d.y["setor8"]
ex = [np.load(CACHE / f"{e}.npy") for e in ("historico", "vizr", "deter", "mapa_setor", "wc_setor", "ponta", "relevo")]


def bloco(ano):
    z = np.load(CACHE / f"s2_setor_{ano}.npz")
    li, S2, idade = z["linhas"], z["X"].astype(float), z["idade"].astype(float)
    S2[~(np.isfinite(idade) & (idade <= MAXI))] = np.nan
    ida = np.where(np.isfinite(idade), idade, np.nan)
    s2f = np.concatenate([S2, np.repeat(ida[:, None, None], 8, 1)], -1)
    s2f = np.concatenate([s2f, np.roll(s2f, 1, 1) + np.roll(s2f, -1, 1)], -1).reshape(len(li) * 8, -1)
    Xb = montar(d, H, li, ex)
    Y = (np.arange(8)[None, :] == s8[li, None]).astype(np.float32).reshape(-1)
    return li, Xb, s2f, Y


li_a, Xa, Sa, Ya = bloco("2024")
li_b, Xb, Sb, Yb = bloco("2025")
st, az, g = s8[li_b].astype(int), d.y["az"][li_b], d.grupo[li_b]
prm = dict(L.PARAMS, min_child_samples=100, reg_lambda=5.0, n_estimators=600)
res = {}
for nome, A, B in (("sem S2", Xa, Xb), ("com S2", np.c_[Xa, Sa], np.c_[Xb, Sb])):
    m = lgb.LGBMClassifier(**prm, n_jobs=8).fit(A, Ya)
    zz = m.predict(B, raw_score=True).reshape(-1, 8)
    p = np.exp(zz - zz.max(1, keepdims=True)); P = p / p.sum(1, keepdims=True)
    res[nome] = P
    mm = metricas_b(P, st, az)
    print(f"{nome}: acerto {mm['acerto']:.4f} ±1 {mm['acerto_pm1']:.4f} NLL {mm['nll']:.4f} erro {mm['erro_ang_medio']:.1f}", flush=True)
P0, P1 = res["sem S2"], res["com S2"]
h0 = (P0.argmax(1) == st).astype(float); h1 = (P1.argmax(1) == st).astype(float)
n0 = -np.log(np.clip(P0[np.arange(len(st)), st], 1e-9, None)); n1 = -np.log(np.clip(P1[np.arange(len(st)), st], 1e-9, None))
ug = np.unique(g); idx_g = {u: np.flatnonzero(g == u) for u in ug}
rng = np.random.default_rng(0); bh, bn = [], []
for _ in range(1000):
    s = np.concatenate([idx_g[u] for u in rng.choice(ug, len(ug))])
    bh.append((h1[s] - h0[s]).mean()); bn.append((n1[s] - n0[s]).mean())
print(f"n = {len(st)} | Δ acerto {100*(h1-h0).mean():+.2f} p.p. [{100*np.percentile(bh,2.5):+.2f}; {100*np.percentile(bh,97.5):+.2f}]"
      f" | Δ NLL {(n1-n0).mean():+.4f} [{np.percentile(bn,2.5):+.4f}; {np.percentile(bn,97.5):+.4f}]", flush=True)
