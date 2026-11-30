"""Avaliação de origem móvel (rolling origin) com LightGBM: para Y = 2022..2025, treina com linhagens que
começaram até Y-1 (parada antecipada em Y-1, treino em <= Y-2), avalia nas linhagens de Y. Compara painel ×
painel + features feitas à mão (nuvem, vizinhança, passagens), nas tarefas A e B (8 setores).
Lê só o pacote compacto `pacote_nitro.parquet` (roda no Nitro, CPU). Uso:
  python -m fogo.origem_movel --pacote cache/pacote_nitro.parquet --saida resultados/origem_movel --nucleos 14"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from fogo.metricas import bootstrap, metricas_a, metricas_b

PARAMS = dict(learning_rate=0.03, num_leaves=63, min_child_samples=100, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, verbose=-1, random_state=0, n_estimators=3000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pacote", type=Path, required=True)
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--nucleos", type=int, default=8)
    a = ap.parse_args()
    a.saida.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = pd.read_parquet(a.pacote)
    painel = [c for c in df.columns if c.startswith("pn__")]
    maos = [c for c in df.columns if c.startswith("hm__")]
    setor = [c for c in df.columns if c.startswith("st__")]
    ano = df["ano_linhagem"].to_numpy()
    t_obs = pd.to_datetime(df["dia_operacional"]) + pd.Timedelta(hours=3)
    cob = df["aval_ok"].to_numpy(bool)
    y = df["y_toque24"].to_numpy(float)
    s8 = df["y_setor8"].to_numpy(float)
    dirok = ~np.isnan(s8) & (s8 < 8)
    linhas = []

    def log(s):
        s = f"[{time.time()-t0:6.0f}s] {s}"
        print(s, flush=True)
        with open(a.saida / "log.txt", "a") as f:
            f.write(s + "\n")

    for Y in (2022, 2023, 2024, 2025):
        # embargo: a linha de treino não pode ter janela de alvo (72 h) entrando em Y
        limite = pd.Timestamp(f"{Y}-01-01") - pd.Timedelta(hours=72)
        tr_all = cob & (ano <= Y - 1) & (t_obs < limite).to_numpy()
        tr_in = tr_all & (ano <= Y - 2)
        va_in = tr_all & (ano == Y - 1)
        te = cob & (ano == Y)
        for tarefa in ("A", "B8"):
            preds = {}
            for nome, cols in (("painel", painel), ("painel+maos", painel + maos)):
                if tarefa == "B8":
                    cols = cols + setor
                    m_tr, m_va, m_te = tr_in & dirok, va_in & dirok, te & dirok
                    alvo = s8
                    mod = lgb.LGBMClassifier(**{**PARAMS, "num_leaves": 31}, objective="multiclass", n_jobs=a.nucleos)
                else:
                    m_tr, m_va, m_te = tr_in, va_in, te
                    alvo = y
                    mod = lgb.LGBMClassifier(**PARAMS, n_jobs=a.nucleos)
                X = df[cols].to_numpy(np.float32)
                mod.fit(X[m_tr], alvo[m_tr].astype(int), eval_set=[(X[m_va], alvo[m_va].astype(int))],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
                it = max(mod.best_iteration_, 50)
                final = lgb.LGBMClassifier(**{**mod.get_params(), "n_estimators": it})
                m_fin = (tr_all & dirok) if tarefa == "B8" else tr_all
                final.fit(X[m_fin], alvo[m_fin].astype(int))
                p = final.predict_proba(X[m_te])
                preds[nome] = p if tarefa == "B8" else p[:, 1]
                np.save(a.saida / f"{tarefa}_{nome.replace('+', '_')}_{Y}.npy", p)
            idx = np.flatnonzero(m_te)
            grupos = df["grupo"].to_numpy()[idx]
            if tarefa == "A":
                yt = y[idx]

                def fn(ii, yt=yt, preds=preds):
                    ma, mb = metricas_a(yt[ii], preds["painel"][ii]), metricas_a(yt[ii], preds["painel+maos"][ii])
                    return {"ap_painel": ma["auc_pr"], "ap_maos": mb["auc_pr"], "dif_ap": mb["auc_pr"] - ma["auc_pr"],
                            "brier_painel": ma["brier"], "brier_maos": mb["brier"]}
            else:
                st, az = s8[idx], df["y_az"].to_numpy()[idx]

                def fn(ii, st=st, az=az, preds=preds):
                    ma = metricas_b(preds["painel"][ii], st[ii], az[ii])
                    mb = metricas_b(preds["painel+maos"][ii], st[ii], az[ii])
                    return {"acerto_painel": ma["acerto"], "acerto_maos": mb["acerto"],
                            "dif_acerto": mb["acerto"] - ma["acerto"], "pm1_painel": ma["acerto_pm1"],
                            "pm1_maos": mb["acerto_pm1"], "erro_ang_painel": ma["erro_ang_medio"],
                            "erro_ang_maos": mb["erro_ang_medio"], "dif_erro_ang": mb["erro_ang_medio"] - ma["erro_ang_medio"]}
            ic = bootstrap(grupos, fn, n=500, seed=Y)
            linhas.append({"ano_teste": Y, "tarefa": tarefa, "n": int(len(idx)), **{k: v for k, v in ic.items()}})
            log(f"Y={Y} {tarefa} n={len(idx)} " + json.dumps({k: [round(x, 4) for x in v] for k, v in ic.items()}))
    pd.DataFrame(linhas).to_json(a.saida / "resumo.json", orient="records", indent=1, force_ascii=False)
    log("fim")


if __name__ == "__main__":
    main()
