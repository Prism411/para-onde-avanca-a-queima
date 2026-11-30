"""Fig. 4 do artigo em TikZ (sem matplotlib): grade polar do uso do solo (grupo dominante em 16 direções × 8 raios),
nuvem de focos e distribuição prevista pela rede (média de 5 sementes) em 3 unidades da validação, escolhidas como as
previsões corretas mais confiantes entre as unidades com pelo menos 8 focos na nuvem. Grava resultados/fig4.tex."""
import numpy as np
import pandas as pd

from fogo.dados import CACHE, RAIZ, arquivos_preds, carregar
from fogo.mapa_polar import RAIOS

d = carregar("estrito")
s8 = d.y["setor8"]
ok = np.flatnonzero(d.aval_ok & (d.split == "validacao") & ~np.isnan(s8) & (s8 < 8))
P = np.mean([pd.read_parquet(f).set_index("linha")[[f"p{k}" for k in range(8)]].reindex(ok).to_numpy()
             for f in arquivos_preds("B8", "Br_set_viz_polar_mapa")], 0)
P = P / P.sum(1, keepdims=True)
hit = P.argmax(1) == s8[ok]
mapa = np.load(CACHE / "mapa_polar.npy")
sel = ok[np.argsort(-(P.max(1) * hit * (d.mascara[ok].sum(1) >= 8)))[:3]]
bordas = np.r_[0, (RAIOS[:-1] + RAIOS[1:]) / 2, RAIOS[-1] + 0.5]   # km
U = 0.26                                                            # cm por anel
CORES = ["usoFloresta", "usoSavana", "usoPastagem", "usoAgricultura", "usoMosaico", "usoNaoComb"]
NOMES = ["N", "NE", "L", "SE", "S", "SO", "O", "NO"]


def ta(az):          # azimute (graus, horário a partir do norte) -> ângulo TikZ
    return 90.0 - az


def anel(rkm):       # raio em km -> raio no desenho (anéis de mesma largura)
    return U * np.interp(rkm, bordas, np.arange(len(bordas)))


L = ["% Gerado por fogo/fig4_tikz.py a partir das previsões; não editar.",
     "\\begin{tikzpicture}[x=1cm,y=1cm,scale=0.88,every node/.style={transform shape}]"]
for j, li in enumerate(sel):
    i = np.flatnonzero(ok == li)[0]
    ox = j * 5.75
    L.append(f"\\begin{{scope}}[shift={{({ox:.2f},0)}}]")
    dom = mapa[li].argmax(0)                       # [16, 8]
    for a in range(16):
        a0, a1 = (a - 1) * 22.5, a * 22.5
        for r in range(8):
            r0, r1 = r * U, (r + 1) * U
            L.append(f"\\fill[{CORES[dom[a, r]]}] ({ta(a0):.1f}:{r0:.3f}) arc[start angle={ta(a0):.1f},end angle={ta(a1):.1f},radius={r0:.3f}]"
                     f" -- ({ta(a1):.1f}:{r1:.3f}) arc[start angle={ta(a1):.1f},end angle={ta(a0):.1f},radius={r1:.3f}] -- cycle;")
    R = 8 * U
    for k in range(8):                             # divisões dos 8 setores
        L.append(f"\\draw[white,line width=0.5pt] (0,0) -- ({ta(k * 45 + 22.5):.1f}:{R:.3f});")
    L.append(f"\\draw[icmclinha,line width=0.4pt] (0,0) circle ({R:.3f});")
    L.append(f"\\node[font=\\sffamily\\tiny,text=icmc,fill=white,inner sep=0.5pt] at (-22:{R - 0.12:.3f}) {{4 km}};")
    p = d.pontos[li].astype(float)
    m = d.mascara[li] & (np.hypot(p[:, 0], p[:, 1]) < bordas[-1])
    for x, y in p[m, :2]:
        az = np.degrees(np.arctan2(x, y)) % 360
        L.append(f"\\fill[icmcescuro] ({ta(az):.1f}:{anel(np.hypot(x, y)):.3f}) circle (0.035);")
    pk = P[i] / P[i].max()
    for k in range(8):                             # distribuição prevista: pétalas azuis
        rr = 0.45 * R * pk[k]
        L.append(f"\\fill[petala,draw=white,line width=0.6pt] (0,0) -- ({ta(k * 45 - 20):.1f}:{rr:.3f}) arc[start angle={ta(k * 45 - 20):.1f},"
                 f"end angle={ta(k * 45 + 20):.1f},radius={rr:.3f}] -- cycle;")
    v = int(s8[li])
    L.append(f"\\draw[-{{Stealth[length=2.2mm]}},line width=1.1pt,icmcescuro] (0,0) -- ({ta(v * 45):.1f}:{R + 0.25:.3f});")
    for k, nm in enumerate(NOMES):
        L.append(f"\\node[font=\\sffamily\\tiny,text=icmc] at ({ta(k * 45):.1f}:{R + 0.45:.3f}) {{{nm}}};")
    dia = f"{d.idx['dia_operacional'].iat[li]:%d/%m/%Y}"
    L.append(f"\\node[font=\\sffamily\\scriptsize\\bfseries,text=icmcescuro] at (0,{R + 0.85:.3f}) {{{dia}: verdade {NOMES[v]}}};")
    L.append("\\end{scope}")
presentes = set()
for li in sel:
    presentes |= set(np.unique(mapa[li].argmax(0)).tolist())
leg = [("usoFloresta", "floresta"), ("usoSavana", "savana e campo"), ("usoPastagem", "pastagem"),
       ("usoAgricultura", "agricultura"), ("usoMosaico", "mosaico de usos"), ("usoNaoComb", "não combustível")]
y = -8 * U - 0.85
leg = [lg for k, lg in enumerate(leg) if k in presentes]
for n, (c, t) in enumerate(leg):
    x = -2.4 + n * 3.0
    L.append(f"\\fill[{c}] ({x:.2f},{y:.2f}) rectangle ++(0.25,0.18); \\node[anchor=west,font=\\sffamily\\scriptsize,text=icmc] at ({x + 0.3:.2f},{y + 0.09:.2f}) {{{t}}};")
y2 = y - 0.45
L.append(f"\\fill[icmcescuro] (0.6,{y2 + 0.09:.2f}) circle (0.05); \\node[anchor=west,font=\\sffamily\\scriptsize,text=icmc] at (0.75,{y2 + 0.09:.2f}) {{foco de entrada (até 03:00)}};")
L.append(f"\\fill[petala] (4.4,{y2:.2f}) rectangle ++(0.25,0.18); \\node[anchor=west,font=\\sffamily\\scriptsize,text=icmc] at (4.7,{y2 + 0.09:.2f}) {{probabilidade prevista}};")
L.append(f"\\draw[-{{Stealth[length=1.6mm]}},line width=0.9pt,icmcescuro] (8.6,{y2 + 0.09:.2f}) -- ++(0.4,0); \\node[anchor=west,font=\\sffamily\\scriptsize,text=icmc] at (9.1,{y2 + 0.09:.2f}) {{setor verdadeiro}};")
L.append("\\end{tikzpicture}")
(RAIZ / "resultados" / "fig4.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
print("ok", len(L))
