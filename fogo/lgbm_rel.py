"""LightGBM no referencial do setor (equivariante): uma linha por (unidade-dia, setor k), alvo = (setor8 == k) e
(multirrótulo) y_setor_24h[k]; features do setor k, ângulos globais projetados em θ_k e vetores das passagens em
componentes radial/tangencial. Probabilidade dos 8 setores = normalização das 8 notas.
Uso: python -m fogo.lgbm_rel [--nucleos 10]"""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np

from fogo.dados import ANGULOS, carregar, feats_feitas_a_mao
from fogo.lgbm import PARAMS, salvar
from fogo.metricas import metricas_b

POR_SETOR = ("exc_tau0.5", "exc_tau2.0", "exc_tau7.0", "frp7d", "frente", "naomemb")


def montar(d, H, linhas, extras=()):
    n = len(linhas)
    th = np.radians(np.arange(8) * 45.0)
    P = d.painel.iloc[linhas]
    absolutos = {c for par in ANGULOS for c in par} | {"u10_d1", "v10_d1"}
    base = P[[c for c in P.columns if c not in absolutos]].to_numpy(np.float32)
    rel = []
    for cs, cc in ANGULOS:
        if cs in P.columns:
            s, c = P[cs].to_numpy()[:, None], P[cc].to_numpy()[:, None]
            rel += [c * np.cos(th) + s * np.sin(th), s * np.cos(th) - c * np.sin(th)]
    ps = d.passagens[linhas].astype(np.float32)
    for j in (-1, -2, -3, -4):
        dx, dy = ps[:, j, 3:4], ps[:, j, 4:5]
        rel += [dx * np.sin(th) + dy * np.cos(th), dx * np.cos(th) - dy * np.sin(th)]
    # centróides da nuvem (membros/frente/não membros) projetados
    for nome in ("memb", "frente", "naomemb"):
        mx, my = H[f"{nome}_mx"].to_numpy()[linhas, None], H[f"{nome}_my"].to_numpy()[linhas, None]
        rel += [mx * np.sin(th) + my * np.cos(th), mx * np.cos(th) - my * np.sin(th)]
    R = np.stack(rel, -1)                                                    # [n,8,r]
    HS = np.stack([H[[f"{p}_s{k}" for p in POR_SETOR]].to_numpy()[linhas] for k in range(8)], 1)
    S = d.setor[linhas]
    # também a soma dos vizinhos imediatos (setores k-1 e k+1) das features por setor
    viz = np.roll(HS, 1, 1) + np.roll(HS, -1, 1)
    ex = [e[linhas] for e in extras]
    ex += [np.roll(e, 1, 1) + np.roll(e, -1, 1) for e in ex]
    porsetor = np.concatenate([S, HS, viz, R] + ex, -1)                     # [n,8,f]
    X = np.concatenate([np.repeat(base, 8, 0), porsetor.reshape(n * 8, -1)], 1)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nucleos", type=int, default=10)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--so_setor8", action="store_true")
    ap.add_argument("--peso", choices=["nenhum", "rcirc", "desloc"], default="nenhum")
    ap.add_argument("--reg", action="store_true", help="regularização mais forte (min_child 300, λ 5); saída lgbm_relreg_*")
    a = ap.parse_args()
    from fogo.dados import CACHE
    extras = [np.load(CACHE / f"{e}.npy") for e in a.extra]
    suf = "".join(f"_{e}" for e in a.extra) + ("" if a.peso == "nenhum" else f"_peso{a.peso}")
    t0 = time.time()
    d = carregar("estrito")
    H = feats_feitas_a_mao(d)
    s8 = d.y["setor8"]
    dirok = ~np.isnan(s8) & (s8 < 8)
    toque = d.y["toque24"] == 1
    for alvo in (("setor8",) if a.so_setor8 else ("setor8", "multirrotulo")):
        base = d.aval_ok & (dirok if alvo == "setor8" else toque)
        linhas = np.flatnonzero(base | (d.treino_ok & (dirok if alvo == "setor8" else toque)))
        X = montar(d, H, linhas, extras)
        if alvo == "setor8":
            Y = (np.arange(8)[None, :] == s8[linhas, None]).astype(np.float32).reshape(-1)
        else:
            Y = d.y["setores"][linhas].reshape(-1)
        sp = np.repeat(d.split[linhas], 8)
        tr = np.repeat(d.treino_ok[linhas], 8)
        va = (sp == "validacao") & np.repeat(d.aval_ok[linhas], 8)
        w = None
        if a.peso != "nenhum":
            import pandas as pd
            from fogo.dados import PACOTE
            mm = pd.read_parquet(PACOTE / "data/evento_dia_modelo", columns=["unidade_id", "dia_operacional",
                                                                          "y_r_circ_24h", "y_desloc_km_24h"])
            mm["dia_operacional"] = pd.to_datetime(mm["dia_operacional"])
            mm = d.idx.merge(mm, on=["unidade_id", "dia_operacional"], how="left")
            v = mm["y_r_circ_24h"].to_numpy() + 0.2 if a.peso == "rcirc" else np.clip(mm["y_desloc_km_24h"].to_numpy(), 0.3, 3.0)
            w = np.repeat(v[linhas], 8)[tr]
        prm = dict(PARAMS, min_child_samples=300, reg_lambda=5.0) if a.reg else PARAMS
        m = lgb.LGBMClassifier(**prm, n_jobs=a.nucleos)
        m.fit(X[tr], Y[tr], sample_weight=w, eval_set=[(X[va], Y[va])], callbacks=[lgb.early_stopping(100, verbose=False)])
        av = np.isin(d.split[linhas], ["validacao", "teste", "prospectivo"]) & d.aval_ok[linhas]
        nota = m.predict(X, raw_score=True).reshape(-1, 8)
        nome = ("lgbm_rel" if alvo == "setor8" else "lgbm_rel_multi").replace("lgbm_rel", "lgbm_relreg" if a.reg else "lgbm_rel") + suf
        p8 = np.exp(nota - nota.max(1, keepdims=True))
        p8 /= p8.sum(1, keepdims=True)
        pm = 1 / (1 + np.exp(-nota))
        if alvo == "setor8":
            salvar(f"B8_{nome}", linhas[av], p8[av])
        else:
            salvar(f"BM_{nome}", linhas[av], pm[av])
            okd = av & dirok[linhas]
            q = pm[okd] / pm[okd].sum(1, keepdims=True)
            salvar(f"B8_{nome}", linhas[okd], q)
        v = (d.split[linhas] == "validacao") & d.aval_ok[linhas]
        vd = v & dirok[linhas]
        P8 = p8 if alvo == "setor8" else pm / pm.sum(1, keepdims=True)
        mv = metricas_b(P8[vd], s8[linhas][vd], d.y["az"][linhas][vd],
                        pm[v & toque[linhas]] if alvo != "setor8" else None,
                        d.y["setores"][linhas][v & toque[linhas]] if alvo != "setor8" else None)
        print(f"[{time.time()-t0:.0f}s] {nome}: it={m.best_iteration_} val "
              f"{json.dumps({k: round(x, 4) for k, x in mv.items()})}", flush=True)


if __name__ == "__main__":
    main()
