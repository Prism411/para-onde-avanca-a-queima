"""Métricas e IC por bootstrap por grupo de linhagem (pareado entre modelos)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def ece_adaptativo(y, p, bins=15):
    o = np.argsort(p)
    partes = np.array_split(o, bins)
    return float(sum(len(b) * abs(y[b].mean() - p[b].mean()) for b in partes if len(b)) / len(y))


def metricas_a(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"n": int(len(y)), "prev": float(y.mean()), "auc_pr": float(average_precision_score(y, p)),
            "auc_roc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, p, labels=[0, 1])), "ece": ece_adaptativo(y, p)}


CENTRO = np.arange(8) * 45.0


def dist_circ(a, b):
    d = np.abs(a - b) % 360.0
    return np.minimum(d, 360.0 - d)


def metricas_b(prob8, setor8, az=None, prob_multi=None, y_multi=None) -> dict:
    """prob8 [n,8] distribuição sobre setores (linhas com direção definida); setor8 [n] verdade 0..7."""
    s = setor8.astype(int)
    pred = prob8.argmax(1)
    dif = np.abs(pred - s) % 8
    dif = np.minimum(dif, 8 - dif)
    top2 = np.argsort(-prob8, 1)[:, :2]
    out = {"n": int(len(s)), "acerto": float((dif == 0).mean()), "acerto_pm1": float((dif <= 1).mean()),
           "top2": float((top2 == s[:, None]).any(1).mean()),
           "nll": float(-np.log(np.clip(prob8[np.arange(len(s)), s], 1e-9, None)).mean())}
    if az is not None:
        # direção média circular da distribuição prevista
        ang = np.radians(CENTRO)
        mu = np.degrees(np.arctan2((prob8 * np.sin(ang)).sum(1), (prob8 * np.cos(ang)).sum(1))) % 360
        e = dist_circ(mu, az)
        out.update({"erro_ang_medio": float(e.mean()), "erro_ang_mediana": float(np.median(e)),
                    "um_menos_cos": float((1 - np.cos(np.radians(e))).mean())})
    if prob_multi is not None:
        aps = [average_precision_score(y_multi[:, k], prob_multi[:, k]) for k in range(8)
               if 0 < y_multi[:, k].sum() < len(y_multi)]
        out["map_setores"] = float(np.mean(aps))
        out["prev_setores"] = float(y_multi.mean())
    return out


def bootstrap(grupos, fn, n=1000, seed=0):
    """fn(indices) -> dict de métricas. Reamostra grupos (linhagens) com reposição. Devolve média e IC 2,5–97,5 %."""
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(grupos, return_inverse=True)
    linhas = np.argsort(inv, kind="stable")
    ini = np.searchsorted(inv[linhas], np.arange(len(ug)))
    fim = np.r_[ini[1:], len(linhas)]
    res = []
    for _ in range(n):
        g = rng.integers(0, len(ug), len(ug))
        ii = np.concatenate([linhas[ini[k]:fim[k]] for k in g])
        res.append(fn(ii))
    chaves = res[0].keys()
    return {k: (float(np.mean([r[k] for r in res])), float(np.percentile([r[k] for r in res], 2.5)),
                float(np.percentile([r[k] for r in res], 97.5))) for k in chaves}
