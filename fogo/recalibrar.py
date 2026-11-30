"""Recalibração adaptativa (online) da expansão: para cada dia D, desloca o logit por b_D ajustado nas linhas dos dias
D−W..D−1 (cujo alvo de 24 h já se resolveu até t_obs de D: a janela da linha D−1 termina em D 03:00). Só usa passado.
Opcional: escala também (Platt online). Uso: python -m fogo.recalibrar A lgbm_estrito A_pas_viz_pt_s0 --janelas 7 14 28"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from fogo.dados import RAIZ, carregar
from fogo.metricas import metricas_a


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ajustar_b(z, y, iters=25, l2=1.0):
    """Newton 1-D em b (log-verossimilhança + penalidade l2 que puxa b para 0 com poucos dados)."""
    b = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(z + b)))
        g = (p - y).sum() + l2 * b
        h = (p * (1 - p)).sum() + l2
        b -= g / h
        if abs(g / h) < 1e-6:
            break
    return b


def recalibrar(dias, z, y, conhecido, W, l2=1.0):
    """dias: índice inteiro do dia de cada linha; conhecido: linhas cujo alvo pode ser usado (cobertura ok)."""
    out = z.copy()
    ud = np.unique(dias)
    ordem = np.argsort(dias, kind="stable")
    ds = dias[ordem]
    ini = np.searchsorted(ds, ud, "left")
    fim = np.searchsorted(ds, ud, "right")
    for k, dd in enumerate(ud):
        a = np.searchsorted(ds, dd - W, "left")
        jan = ordem[a:ini[k]]
        jan = jan[conhecido[jan]]
        b = ajustar_b(z[jan], y[jan], l2=l2) if len(jan) >= 20 else 0.0
        out[ordem[ini[k]:fim[k]]] = z[ordem[ini[k]:fim[k]]] + b
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tipo")
    ap.add_argument("modelos", nargs="+")
    ap.add_argument("--janelas", type=int, nargs="+", default=[7, 14, 28])
    ap.add_argument("--split", default="validacao")
    a = ap.parse_args()
    d = carregar("estrito", com_cache=False)
    dia_num = (d.idx["dia_operacional"] - d.idx["dia_operacional"].min()).dt.days.to_numpy()
    y_all = np.nan_to_num(d.y["toque24"])
    pr = RAIZ / "resultados" / "preds"
    alvo = d.aval_ok & (d.split == a.split)
    for nome in a.modelos:
        from fogo.dados import arquivos_preds
        arqs = arquivos_preds("A", nome)
        df = sum(pd.read_parquet(f).set_index("linha") for f in arqs) / len(arqs)
        col = "p_bruto" if "p_bruto" in df.columns else "p"
        li = df.index.to_numpy()
        z = logit(df[col].to_numpy())
        y = y_all[li]
        conhecido = d.y["def24"][li]   # cobertura_alvo_ok olha D+1: não usar no ajuste online
        m = alvo[li]
        base = metricas_a(y[m], 1 / (1 + np.exp(-z[m])))
        print(f"{nome:22s} sem recal.: " + " ".join(f"{k}={base[k]:.4f}" for k in ("auc_pr", "brier", "log_loss", "ece")))
        for W in a.janelas:
            zr = recalibrar(dia_num[li], z, y, conhecido, W)
            r = metricas_a(y[m], 1 / (1 + np.exp(-zr[m])))
            print(f"{'':22s} W={W:3d} dias : " + " ".join(f"{k}={r[k]:.4f}" for k in ("auc_pr", "brier", "log_loss", "ece")))
            pd.DataFrame({"linha": li, "p": 1 / (1 + np.exp(-zr))}).to_parquet(pr / f"A_{nome}_recal{W}.parquet")


if __name__ == "__main__":
    main()
