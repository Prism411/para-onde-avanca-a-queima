"""T63: diagnóstico do erro de sentido (setor oposto) da rede congelada, só na VALIDAÇÃO 2024 (teste não é usado).
Pergunta: o erro oposto vem de persistência (a rede segue o deslocamento das últimas 24 h e a queima inverte) ou do eixo
da forma (a rede acha o eixo e escolhe a ponta errada)? Uso: python -m fogo.diag_sentido"""
import json

import numpy as np
import pandas as pd

from fogo.dados import RAIZ, arquivos_preds, carregar

d = carregar("estrito", com_cache=False)
s8 = d.y["setor8"]
ix = np.flatnonzero(d.aval_ok & (d.split == "validacao") & ~np.isnan(s8) & (s8 < 8))
st = s8[ix].astype(int)
Ps = [pd.read_parquet(f).set_index("linha")[[f"p{k}" for k in range(8)]].reindex(ix).to_numpy()
      for f in arquivos_preds("B8", "Br_set_viz_polar_mapa")]
P = np.mean(Ps, 0); P /= P.sum(1, keepdims=True)
pr = P.argmax(1)
dist = lambda a, b: np.minimum((a - b) % 8, 8 - (a - b) % 8)


def setor_de(sin, cos):
    az = np.degrees(np.arctan2(sin, cos)) % 360
    return (((az + 22.5) % 360) // 45).astype(int)


pn = d.painel.iloc[ix]
tem_ant = pn["desloc_frente_24h_az_sin"].notna().to_numpy()
ant = setor_de(pn["desloc_frente_24h_az_sin"].fillna(0).to_numpy(), pn["desloc_frente_24h_az_cos"].fillna(1).to_numpy())
eixo = setor_de(pn["eixo_azimute_graus_sin"].fillna(0).to_numpy(), pn["eixo_azimute_graus_cos"].fillna(1).to_numpy())
dd = dist(pr, st)
op = dd == 4
out = {"n": int(len(ix)), "acerto": round(float((dd == 0).mean()), 4), "frac_oposto": round(float(op.mean()), 4)}
# persistência: a previsão segue o deslocamento anterior?
for nome, m in (("todos", np.ones_like(op)), ("erro_oposto", op), ("acerto", dd == 0)):
    mm = m & tem_ant
    out[f"prev_igual_anterior_{nome}"] = round(float((dist(pr[mm], ant[mm]) <= 0).mean()), 4)
    out[f"verdade_igual_anterior_{nome}"] = round(float((dist(st[mm], ant[mm]) <= 0).mean()), 4)
    out[f"verdade_oposta_anterior_{nome}"] = round(float((dist(st[mm], ant[mm]) == 4).mean()), 4)
# eixo da forma (mod 4: eixo não tem sentido)
ax = lambda s: s % 4
for nome, m in (("erro_oposto", op), ("acerto", dd == 0)):
    out[f"verdade_no_eixo_{nome}"] = round(float((ax(st[m]) == ax(eixo[m])).mean()), 4)
# quanto a inversão (verdade oposta ao deslocamento anterior) pesa nos erros opostos
inv = tem_ant & (dist(st, ant) == 4)
out["frac_inversao_geral"] = round(float(inv.mean()), 4)
out["acerto_quando_inverte"] = round(float((dd[inv] == 0).mean()), 4)
out["oposto_quando_inverte"] = round(float(op[inv].mean()), 4)
out["acerto_quando_continua"] = round(float((dd[tem_ant & (dist(st, ant) == 0)] == 0).mean()), 4)
# confiança: o erro oposto é confiante?
conf = P.max(1)
out["conf_media_oposto"] = round(float(conf[op].mean()), 4)
out["conf_media_acerto"] = round(float(conf[dd == 0].mean()), 4)
# massa no setor verdadeiro quando erra oposto (segunda escolha?)
seg = np.argsort(-P, 1)[:, 1]
out["oposto_verdade_e_2a_escolha"] = round(float((seg[op] == st[op]).mean()), 4)
(RAIZ / "resultados" / "diag_sentido.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
