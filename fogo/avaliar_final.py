"""Avaliação final (F6): teste 2025 e prospectivo 2026, IC 95 % por bootstrap por linhagem e diferença pareada
contra a referência. As sementes de cada configuração GNN são promediadas (ensemble).
Uso: python -m fogo.avaliar_final --A A_todos A_mlp --B B_todos_c8 B_mlp --saida resultados/final"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fogo.dados import RAIZ, carregar  # noqa: E402
from fogo.metricas import CENTRO, bootstrap, dist_circ, metricas_a, metricas_b  # noqa: E402

PRED = RAIZ / "resultados" / "preds"


def ler(prefixo, nome):
    """`a+b+c` = média das probabilidades dos componentes (cada um já promediado nas sementes)."""
    if "+" in nome:
        partes = [ler(prefixo, n)[0] for n in nome.split("+")]
        idx = partes[0].index
        cols = partes[0].columns
        for q in partes[1:]:
            idx = idx.intersection(q.index)
            cols = cols.intersection(q.columns)
        return sum(q.loc[idx, cols] for q in partes) / len(partes), len(partes)
    from fogo.dados import arquivos_preds
    dfs = [pd.read_parquet(a).set_index("linha") for a in arquivos_preds(prefixo, nome)]
    if not dfs:
        raise FileNotFoundError(f"{prefixo}_{nome}")
    df = sum(dfs) / len(dfs)
    return df, len(dfs)


def temperatura_val(d, df):
    from scipy.optimize import minimize_scalar
    s8 = d.y["setor8"]
    ok = np.flatnonzero(d.aval_ok & (d.split == "validacao") & ~np.isnan(s8) & (s8 < 8))
    P = df[[f"p{k}" for k in range(8)]].reindex(ok).to_numpy()
    P = P / P.sum(1, keepdims=True)
    st = s8[ok].astype(int)

    def nll(T):
        Q = P ** (1 / T)
        Q = Q / Q.sum(1, keepdims=True)
        return -np.log(np.clip(Q[np.arange(len(st)), st], 1e-12, None)).mean()

    return float(minimize_scalar(nll, bounds=(0.3, 3), method="bounded").x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", nargs="+", required=True)
    ap.add_argument("--B", nargs="+", required=True)
    ap.add_argument("--refA", default="lgbm_estrito")
    ap.add_argument("--refB", default="lgbm_estrito")
    ap.add_argument("--saida", type=Path, default=RAIZ / "resultados" / "final")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--splits", nargs="+", default=["teste", "prospectivo"])
    a = ap.parse_args()
    a.saida.mkdir(parents=True, exist_ok=True)
    d = carregar("estrito", com_cache=False)
    rel = {"A": [], "B": []}
    for split in a.splits:
        # ---------- A
        ok = np.flatnonzero(d.aval_ok & (d.split == split))
        refs = {}
        for nome in [a.refA, f"{a.refA}_maos", "excitacao_logistica"] + a.A:
            df, ns = ler("A", nome)
            refs[nome] = df["p"].reindex(ok).to_numpy()
            if "p_bruto" in df.columns:          # sem a temperatura ajustada em 2024 (prevalência muda por ano)
                refs[f"{nome}[bruto]"] = df["p_bruto"].reindex(ok).to_numpy()
        y = d.y["toque24"][ok]
        g = d.grupo[ok]
        for nome, p in refs.items():
            assert not np.isnan(p).any(), nome

            def fn(ii, p=p):
                m = metricas_a(y[ii], p[ii])
                r = metricas_a(y[ii], refs[a.refA][ii])
                return {**m, "dif_auc_pr": m["auc_pr"] - r["auc_pr"], "dif_brier": m["brier"] - r["brier"]}

            ic = bootstrap(g, fn, a.n_boot)
            pont = metricas_a(y, p)
            rel["A"].append({"split": split, "modelo": nome, **{k: round(v, 4) for k, v in pont.items()},
                             **{f"ic_{k}": [round(x, 4) for x in ic[k][1:]] for k in
                                ("auc_pr", "brier", "dif_auc_pr", "dif_brier")}})
            print("A", split, nome, json.dumps(rel["A"][-1]), flush=True)
        # confiabilidade
        fig, ax = plt.subplots(figsize=(4, 4))
        for nome, p in refs.items():
            if nome in (a.refA, a.A[0]):
                o = np.argsort(p)
                partes = np.array_split(o, 15)
                ax.plot([p[b].mean() for b in partes], [y[b].mean() for b in partes], "o-", label=nome)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlabel("probabilidade prevista")
        ax.set_ylabel("frequência observada")
        ax.set_title(f"Confiabilidade — {split}")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(a.saida / f"confiabilidade_{split}.png", dpi=150)
        plt.close(fig)
        # ---------- B (8 setores, direção definida)
        s8 = d.y["setor8"]
        okb = np.flatnonzero(d.aval_ok & (d.split == split) & ~np.isnan(s8) & (s8 < 8))
        st, az, gb = s8[okb].astype(int), d.y["az"][okb], d.grupo[okb]
        okm = np.flatnonzero(d.aval_ok & (d.split == split) & (d.y["toque24"] == 1))
        ym = d.y["setores"][okm]
        probs, multi = {}, {}
        for nome in [a.refB, f"{a.refB}_maos", "climatologia", "mais_excitacao", "mais_combustivel"] + a.B:
            base_nome = nome.removesuffix("@T")
            df, _ = ler("B8", base_nome)
            P = df[[f"p{k}" for k in range(8)]].reindex(okb).to_numpy()
            P = P / P.sum(1, keepdims=True)
            if nome.endswith("@T"):          # temperatura ajustada na VALIDAÇÃO (NLL), aplicada aqui
                T = temperatura_val(d, df)
                P = P ** (1 / T)
                P = P / P.sum(1, keepdims=True)
                print(f"{nome}: T={T:.3f} (ajustada em 2024)")
            probs[nome] = P
            try:
                dm, _ = ler("BM", nome)
                multi[nome] = dm[[f"p{k}" for k in range(8)]].reindex(okm).to_numpy()
            except FileNotFoundError:
                pass
        for nome, P in probs.items():
            assert not np.isnan(P).any(), nome

            def fn(ii, P=P):
                m = metricas_b(P[ii], st[ii], az[ii])
                r = metricas_b(probs[a.refB][ii], st[ii], az[ii])
                return {**m, "dif_acerto": m["acerto"] - r["acerto"],
                        "dif_erro_ang": m["erro_ang_medio"] - r["erro_ang_medio"]}

            ic = bootstrap(gb, fn, a.n_boot)
            pont = metricas_b(P, st, az, multi.get(nome), ym if nome in multi else None)
            # acerto por faixa de confiança (probabilidade máxima)
            conf = P.max(1)
            q = np.quantile(conf, [0.5, 0.8, 0.9])
            faixas = {f"acerto_top{int((1-x)*100)}pct": float((P.argmax(1) == st)[conf >= qq].mean())
                      for x, qq in zip([0.5, 0.8, 0.9], q)}
            rel["B"].append({"split": split, "modelo": nome, **{k: round(v, 4) for k, v in pont.items()},
                             **{k: round(v, 4) for k, v in faixas.items()},
                             **{f"ic_{k}": [round(x, 4) for x in ic[k][1:]] for k in
                                ("acerto", "acerto_pm1", "erro_ang_medio", "dif_acerto", "dif_erro_ang")}})
            print("B", split, nome, json.dumps(rel["B"][-1]), flush=True)
        # rosa dos erros
        fig, axs = plt.subplots(1, 2, subplot_kw={"projection": "polar"}, figsize=(7, 3.6))
        for ax, nome in zip(axs, [a.refB, a.B[0]]):
            P = probs[nome]
            ang = np.radians(CENTRO)
            mu = np.degrees(np.arctan2((P * np.sin(ang)).sum(1), (P * np.cos(ang)).sum(1))) % 360
            e = (mu - az + 180) % 360 - 180
            ax.hist(np.radians(e), bins=36)
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            ax.set_title(f"{nome}\nerro médio {dist_circ(mu, az).mean():.1f}°", fontsize=8)
        fig.tight_layout()
        fig.savefig(a.saida / f"rosa_erros_{split}.png", dpi=150)
        plt.close(fig)
    for t in ("A", "B"):
        pd.DataFrame(rel[t]).to_json(a.saida / f"final_{t}.json", orient="records", indent=1, force_ascii=False)


if __name__ == "__main__":
    main()


def composicao(d, nomeA, nomeB, split, n_boot=500):
    """Log loss do produto A×B por linha: sem toque −log(1−pA); toque sem direção definida −log(pA);
    direção definida −log(pA·p_setor). Bootstrap por linhagem."""
    from fogo.metricas import bootstrap as _bs
    ok = np.flatnonzero(d.aval_ok & (d.split == split))
    pa = ler("A", nomeA)[0]["p"].reindex(ok).to_numpy()
    s8 = d.y["setor8"][ok]
    toque = d.y["toque24"][ok] == 1
    dirok = toque & ~np.isnan(s8) & (s8 < 8)
    dfb = ler("B8", nomeB.removesuffix("@T"))[0]
    pb = dfb[[f"p{k}" for k in range(8)]].reindex(ok[dirok]).to_numpy()
    pb = pb / pb.sum(1, keepdims=True)
    if nomeB.endswith("@T"):
        T = temperatura_val(d, dfb)
        pb = pb ** (1 / T)
        pb = pb / pb.sum(1, keepdims=True)
    ps = np.full(len(ok), np.nan)
    ps[dirok] = pb[np.arange(dirok.sum()), s8[dirok].astype(int)]
    pa = np.clip(pa, 1e-6, 1 - 1e-6)
    ll = np.where(~toque, -np.log(1 - pa), np.where(dirok, -np.log(pa * np.clip(ps, 1e-9, None)), -np.log(pa)))
    return _bs(d.grupo[ok], lambda ii: {"logloss_composto": float(ll[ii].mean())}, n_boot)["logloss_composto"]
