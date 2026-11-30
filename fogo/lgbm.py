"""Baselines e controles com árvores (CPU). Grava previsões por linha em resultados/preds/ para o bootstrap pareado.
Só a validação (2024) é impressa aqui; teste e prospectivo ficam para a avaliação final (F6).
Uso: python -m fogo.lgbm [--nucleos 8]"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from fogo.dados import RAIZ, carregar, feats_feitas_a_mao
from fogo.metricas import metricas_a, metricas_b

OUT = RAIZ / "resultados" / "preds"
PARAMS = dict(learning_rate=0.03, num_leaves=63, min_child_samples=100, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, verbose=-1, random_state=0, n_estimators=3000)


def salvar(nome, linhas, prob):
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"linha": linhas})
    prob = np.asarray(prob)
    if prob.ndim == 1:
        df["p"] = prob
    else:
        for k in range(prob.shape[1]):
            df[f"p{k}"] = prob[:, k]
    df.to_parquet(OUT / f"{nome}.parquet")


def tarefa_a(d, X, nome, nucleos, log):
    y = d.y["toque24"]
    tr = d.treino_ok
    va = d.aval_ok & (d.split == "validacao")
    m = lgb.LGBMClassifier(**PARAMS, n_jobs=nucleos)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    av = d.aval_ok & np.isin(d.split, ["validacao", "teste", "prospectivo"])
    p = m.predict_proba(X[av])[:, 1]
    salvar(f"A_{nome}", np.flatnonzero(av), p)
    mv = metricas_a(y[va], m.predict_proba(X[va])[:, 1])
    log(f"A {nome}: it={m.best_iteration_} val {json.dumps({k: round(v, 4) for k, v in mv.items()})}")
    return m


def tarefa_b_multiclasse(d, X, nome, nucleos, log):
    s8 = d.y["setor8"]
    dirok = ~np.isnan(s8) & (s8 < 8)
    tr = d.treino_ok & dirok
    va = d.aval_ok & dirok & (d.split == "validacao")
    m = lgb.LGBMClassifier(**{**PARAMS, "num_leaves": 31}, objective="multiclass", n_jobs=nucleos)
    m.fit(X[tr], s8[tr].astype(int), eval_set=[(X[va], s8[va].astype(int))],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    av = d.aval_ok & dirok & np.isin(d.split, ["validacao", "teste", "prospectivo"])
    salvar(f"B8_{nome}", np.flatnonzero(av), m.predict_proba(X[av]))
    mv = metricas_b(m.predict_proba(X[va]), s8[va], d.y["az"][va])
    log(f"B8 {nome}: it={m.best_iteration_} val {json.dumps({k: round(v, 4) for k, v in mv.items()})}")


def tarefa_b_multirrotulo(d, X, nome, nucleos, log, HS=None):
    """Formato longo (linha, setor) com as covariáveis do setor; uma árvore só, setor como feature."""
    toque = d.y["toque24"] == 1
    base = d.aval_ok & toque
    linhas = np.flatnonzero(base)
    nl = len(linhas)
    S = d.setor[linhas] if HS is None else np.concatenate([d.setor[linhas], HS[linhas]], -1)
    Xs = S.reshape(nl * 8, -1)
    rep = np.repeat(np.arange(nl), 8)
    sk = np.tile(np.arange(8), nl)
    XL = np.c_[X[linhas][rep], Xs, sk]
    yl = d.y["setores"][linhas].reshape(-1)
    sp = d.split[linhas][rep]
    trl = (d.treino_ok[linhas][rep]) & (sp == "treino")
    val = sp == "validacao"
    m = lgb.LGBMClassifier(**PARAMS, n_jobs=nucleos)
    m.fit(XL[trl], yl[trl], eval_set=[(XL[val], yl[val])], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    av = np.isin(sp, ["validacao", "teste", "prospectivo"])
    p = np.zeros(nl * 8)
    p[av] = m.predict_proba(XL[av])[:, 1]
    P = p.reshape(nl, 8)
    sel = np.isin(d.split[linhas], ["validacao", "teste", "prospectivo"])
    salvar(f"BM_{nome}", linhas[sel], P[sel])
    v = d.split[linhas] == "validacao"
    s8 = d.y["setor8"][linhas]
    dirok = v & ~np.isnan(s8) & (s8 < 8)
    prob8 = P[dirok] / P[dirok].sum(1, keepdims=True).clip(1e-9)
    mv = metricas_b(prob8, s8[dirok], d.y["az"][linhas][dirok], P[v], d.y["setores"][linhas][v])
    log(f"BM {nome}: it={m.best_iteration_} val {json.dumps({k: round(v, 4) for k, v in mv.items()})}")


def triviais(d, H, log):
    s8 = d.y["setor8"]
    dirok = ~np.isnan(s8) & (s8 < 8)
    va = d.aval_ok & dirok & (d.split == "validacao")
    av = d.aval_ok & dirok & np.isin(d.split, ["validacao", "teste", "prospectivo"])
    freq = np.bincount(s8[d.treino_ok & dirok].astype(int), minlength=8).astype(float)
    freq /= freq.sum()
    um = lambda k: np.eye(8)[k] * 0.86 + 0.02  # noqa: E731  (quase one-hot, para NLL finita)
    combust = d.setor[:, :, [1, 2, 3, 5]].sum(-1)  # savana/campo, pastagem, agricultura, mosaico
    exc = np.stack([H[f"exc_tau0.5_s{k}"].to_numpy() for k in range(8)], 1)
    regras = {"climatologia": np.tile(freq, (len(d.split), 1)), "mais_combustivel": um(combust.argmax(1)),
              "mais_excitacao": um(exc.argmax(1))}
    for nome, P in regras.items():
        salvar(f"B8_{nome}", np.flatnonzero(av), P[av])
        mv = metricas_b(P[va], s8[va], d.y["az"][va])
        log(f"B8 {nome}: val {json.dumps({k: round(v, 4) for k, v in mv.items()})}")
    # A: processo pontual simplificado (excitação com núcleos exponenciais) por regressão logística
    y = d.y["toque24"]
    cols = [c for c in H.columns if c.startswith("exc_") or c in ("memb_n", "frente_n", "naomemb_n")]
    Z = np.log1p(H[cols].to_numpy())
    sc = StandardScaler().fit(Z[d.treino_ok])
    lr = LogisticRegression(max_iter=2000).fit(sc.transform(Z[d.treino_ok]), y[d.treino_ok])
    ava = d.aval_ok & np.isin(d.split, ["validacao", "teste", "prospectivo"])
    salvar("A_excitacao_logistica", np.flatnonzero(ava), lr.predict_proba(sc.transform(Z[ava]))[:, 1])
    vaa = d.aval_ok & (d.split == "validacao")
    log(f"A excitacao_logistica: val {json.dumps({k: round(v, 4) for k, v in metricas_a(y[vaa], lr.predict_proba(sc.transform(Z[vaa]))[:, 1]).items()})}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nucleos", type=int, default=8)
    ap.add_argument("--so", nargs="*", default=None)
    a = ap.parse_args()
    t0 = time.time()
    arq = RAIZ / "resultados" / "lgbm.log"
    arq.parent.mkdir(parents=True, exist_ok=True)

    def log(s):
        s = f"[{time.time()-t0:6.0f}s] {s}"
        print(s, flush=True)
        with open(arq, "a") as f:
            f.write(s + "\n")

    for conj in ("estrito", "retro"):
        d = carregar(conj)
        H = feats_feitas_a_mao(d)
        P = d.painel.to_numpy(np.float32)
        XH = np.c_[P, H.to_numpy()]
        XS = np.c_[P, d.setor.reshape(len(P), -1)]
        XSH = np.c_[XS, H.to_numpy()]
        log(f"conjunto {conj}: painel {P.shape[1]} feitas_a_mao {H.shape[1]}")
        if conj == "estrito":
            triviais(d, H, log)
        tarefa_a(d, P, f"lgbm_{conj}", a.nucleos, log)
        tarefa_a(d, XH, f"lgbm_{conj}_maos", a.nucleos, log)
        tarefa_b_multiclasse(d, XS, f"lgbm_{conj}", a.nucleos, log)
        tarefa_b_multiclasse(d, XSH, f"lgbm_{conj}_maos", a.nucleos, log)
        tarefa_b_multirrotulo(d, P, f"lgbm_{conj}", a.nucleos, log)
        HS = np.stack([H[[f"{p}_s{k}" for p in ("exc_tau0.5", "exc_tau2.0", "exc_tau7.0", "frp7d", "frente", "naomemb")]].to_numpy()
                       for k in range(8)], 1)
        tarefa_b_multirrotulo(d, XH, f"lgbm_{conj}_maos", a.nucleos, log, HS)
    log("fim")


if __name__ == "__main__":
    main()
