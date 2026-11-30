"""Fig. 5 do artigo (teste 2025): (a) acerto por faixa de deslocamento com IC 95 %; (b) acerto por quartil de confiança
da previsão contra a diagonal. Lê resultados/numeros_artigo.json; grava resultados/fig5_erros.pdf."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fogo.dados import RAIZ

N = json.loads((RAIZ / "resultados" / "numeros_artigo.json").read_text())
AZ, ESC, CINZA = "#257DE0", "#223550", "#98A2B0"
plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.4), constrained_layout=True)

fx = N["revisao"]["teste"]["faixas_juntas"]
rot = ["< 1 km", "1 a 2 km", "≥ 2 km"]
y = [100 * f["acerto"] for f in fx]
lo = [100 * (f["acerto"] - f["ic95"][0]) for f in fx]
hi = [100 * (f["ic95"][1] - f["acerto"]) for f in fx]
a.bar(rot, y, color=AZ, width=0.6, yerr=[lo, hi], capsize=3, ecolor=ESC)
for i, f in enumerate(fx):
    a.text(i, 1.5, f"n = {f['n']:,}".replace(",", "."), ha="center", color="white", fontsize=7)
a.axhline(12.5, color=CINZA, ls="--", lw=1)
a.text(2.45, 13.3, "acaso", color=CINZA, ha="right", fontsize=7)
a.set_ylabel("acerto do setor (%)")
a.set_xlabel("deslocamento real")
a.set_ylim(0, 50)
a.set_title("(a)", loc="left", fontsize=8)

q = N["calibracao"]["teste"]["quartis"]
cx = [100 * r["confianca_media"] for r in q]
cy = [100 * r["acerto"] for r in q]
b.plot([10, 45], [10, 45], color=CINZA, ls="--", lw=1)
b.text(44, 41, "calibração perfeita", color=CINZA, ha="right", fontsize=7, rotation=33)
b.plot(cx, cy, "o-", color=AZ, mec=ESC, ms=4)
for i, (x_, y_) in enumerate(zip(cx, cy)):
    b.annotate(f"Q{i + 1}", (x_, y_), textcoords="offset points", xytext=(-4, 5), fontsize=7, color=ESC, ha="right")
b.set_xlabel("confiança da previsão (%)")
b.set_ylabel("acerto do setor (%)")
b.set_xlim(10, 45); b.set_ylim(10, 45)
b.set_title("(b)", loc="left", fontsize=8)
fig.savefig(RAIZ / "resultados" / "fig5_erros.pdf")
print("ok")
