"""Origem móvel para a árvore no referencial do setor (mesma regra de treino.py: treino = ano da linhagem ≤ Y−2 com t_obs
antes de Y−1 menos 72 h; parada antecipada em Y−1; avaliação em Y). Compara dois conjuntos de variáveis extras, pareado,
com IC por linhagem. 2025 nunca é usado. Uso: python -m fogo.lgbm_rel_om --a <extras...> --b <extras...> [--anos 2022 2023 2024]"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

from fogo.dados import CACHE, carregar, feats_feitas_a_mao
from fogo.lgbm_rel import PARAMS, montar
from fogo.metricas import metricas_b


def rodar(d, H, s8, extras, Y, nucleos):
    dirok = ~np.isnan(s8) & (s8 < 8)
    t_obs = (d.idx["dia_operacional"] + pd.Timedelta(hours=3)).to_numpy()
    lim = np.datetime64(f"{Y - 1}-01-01") - np.timedelta64(72, "h")
    ano = d.ano_linhagem
    tr_l = d.aval_ok & dirok & (ano <= Y - 2) & (t_obs < lim)
    es_l = d.aval_ok & dirok & (ano == Y - 1)
    te_l = d.aval_ok & dirok & (ano == Y)
    linhas = np.flatnonzero(tr_l | es_l | te_l)
    X = montar(d, H, linhas, extras)
    Yb = (np.arange(8)[None, :] == s8[linhas, None]).astype(np.float32).reshape(-1)
    tr, es = np.repeat(tr_l[linhas], 8), np.repeat(es_l[linhas], 8)
    m = lgb.LGBMClassifier(**PARAMS, n_jobs=nucleos)
    m.fit(X[tr], Yb[tr], eval_set=[(X[es], Yb[es])], callbacks=[lgb.early_stopping(100, verbose=False)])
    te = te_l[linhas]
    z = m.predict(X[np.repeat(te, 8)], raw_score=True).reshape(-1, 8)
    p = np.exp(z - z.max(1, keepdims=True))
    return linhas[te], p / p.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="*", default=[])
    ap.add_argument("--b", nargs="*", default=[])
    ap.add_argument("--anos", nargs="*", type=int, default=[2022, 2023, 2024])
    ap.add_argument("--nucleos", type=int, default=12)
    a = ap.parse_args()
    d = carregar("estrito")
    H = feats_feitas_a_mao(d)
    s8 = d.y["setor8"]
    ea = [np.load(CACHE / f"{e}.npy") for e in a.a]
    eb = [np.load(CACHE / f"{e}.npy") for e in a.b]
    rng = np.random.default_rng(0)
    for Y in a.anos:
        la, pa = rodar(d, H, s8, ea, Y, a.nucleos)
        lb, pb = rodar(d, H, s8, eb, Y, a.nucleos)
        assert (la == lb).all()
        st, az, g = s8[la].astype(int), d.y["az"][la], d.grupo[la]
        ma, mb = metricas_b(pa, st, az), metricas_b(pb, st, az)
        dh = (pb.argmax(1) == st).astype(float) - (pa.argmax(1) == st)
        dn = -np.log(pb[np.arange(len(st)), st]) + np.log(pa[np.arange(len(st)), st])
        ug = np.unique(g)
        ix = {u: np.flatnonzero(g == u) for u in ug}
        bs = []
        for _ in range(1000):
            s = np.concatenate([ix[u] for u in rng.choice(ug, len(ug))])
            bs.append((dh[s].mean(), dn[s].mean()))
        bs = np.array(bs)
        print(f"{Y}: n={len(st)} | A {ma['acerto']:.3f} / NLL {ma['nll']:.4f} / {ma['erro_ang_medio']:.1f}° | "
              f"B {mb['acerto']:.3f} / {mb['nll']:.4f} / {mb['erro_ang_medio']:.1f}° | Δ acerto {dh.mean():+.4f} "
              f"[{np.percentile(bs[:, 0], 2.5):+.4f}; {np.percentile(bs[:, 0], 97.5):+.4f}] | Δ NLL {dn.mean():+.4f} "
              f"[{np.percentile(bs[:, 1], 2.5):+.4f}; {np.percentile(bs[:, 1], 97.5):+.4f}]", flush=True)


if __name__ == "__main__":
    main()
