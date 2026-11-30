"""Desfazer a ambiguidade de ponta (erro de 180° nas unidades alongadas): para cada setor k, com os pontos MEMBROS
projetados na direção θ_k (u = dx·sen θ + dy·cos θ):
0) gradiente de idade: média de u ponderada pela recência (exp(−idade/24 h)) menos a média simples (a ponta nova puxa);
1) idade média dos pontos na ponta (20 % mais extremos em θ_k) − idade média geral;
2) fração de pontos marcados como frente na ponta;  3) extensão até a ponta (máx u);  4) FRP médio na ponta − geral.
Saída cache/ponta.npy [N, 8, 5]. Colunas dos pontos: dx dy idade logfrp sat3 noite scan track conf membro frente."""
import numpy as np

from fogo.dados import CACHE, carregar

def calcular(pontos, mascara, tau=24.0):
    """[N, 128, 13] e [N, 128] → [N, 8, 5]; usado também dentro do treino (unidades dos arcos).
    A idade dos pontos está em DIAS: tau=24 (v1, histórico) deixa o peso de recência quase constante (erro); v2 usa tau=1."""
    th = np.radians(np.arange(8) * 45.0)
    out = np.zeros((len(pontos), 8, 5), np.float32)
    B = 20000
    for i0 in range(0, len(pontos), B):
        _bloco(pontos, mascara, i0, B, th, out, tau)
    return np.nan_to_num(out)


def _bloco(pontos, mascara, i0, B, th, out, tau):
    P = pontos[i0:i0 + B].astype(np.float32)
    m = mascara[i0:i0 + B] & (P[..., 11] > 0.5)
    m = np.where(m.any(1, keepdims=True), m, mascara[i0:i0 + B])
    w = m.astype(np.float32)
    n = w.sum(1, keepdims=True) + 1e-6
    idade, frp, fr = P[..., 2], P[..., 3], P[..., 12]
    rec = np.exp(-np.clip(idade, 0, None) / tau) * w
    for k in range(8):
        u = P[..., 0] * np.sin(th[k]) + P[..., 1] * np.cos(th[k])
        um = (u * w).sum(1, keepdims=True) / n
        out[i0:i0 + B, k, 0] = ((u * rec).sum(1) / (rec.sum(1) + 1e-6)) - um[:, 0]
        uu = np.where(m, u, -np.inf)
        q = np.nanquantile(np.where(m, u, np.nan), 0.8, axis=1, keepdims=True)
        tip = m & (u >= q)
        nt = tip.sum(1) + 1e-6
        out[i0:i0 + B, k, 1] = (idade * tip).sum(1) / nt - (idade * w).sum(1) / n[:, 0]
        out[i0:i0 + B, k, 2] = (fr * tip).sum(1) / nt
        out[i0:i0 + B, k, 3] = np.where(np.isfinite(uu.max(1)), uu.max(1), 0)
        out[i0:i0 + B, k, 4] = (frp * tip).sum(1) / nt - (frp * w).sum(1) / n[:, 0]


if __name__ == "__main__":
    d = carregar("estrito")
    import sys
    v2 = "--v2" in sys.argv
    out = calcular(d.pontos, d.mascara, tau=1.0 if v2 else 24.0)
    np.save(CACHE / ("ponta_v2.npy" if v2 else "ponta.npy"), out)
    print(out.shape, np.abs(out).mean((0, 1)).round(3))
