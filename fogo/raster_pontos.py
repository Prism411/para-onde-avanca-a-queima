"""Fusão precoce: rasteriza a nuvem de focos na MESMA grade polar do mapa (16 direções × 8 raios), para o ramo do mapa ver
fogo e uso do solo célula a célula. Canais (uint8, 0..9, como o mapa): 0 nº de membros (log), 1 nº de membros das últimas
24 h (log), 2 idade média dos membros (dias, 0..9), 3 FRP máximo (log FRP do ponto), 4 nº de não membros (log).
Colunas dos pontos: dx dy idade(dias) logfrp sat3 noite scan track conf membro frente."""
import numpy as np

NDIR = 16                                              # mesma grade de fogo/mapa_polar.py (sem importar rasterio)
RAIOS = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])

BORDAS = np.r_[0.0, (RAIOS[:-1] + RAIOS[1:]) / 2, np.inf]


def rasterizar(pontos, mascara, bloco=20000):
    n = len(pontos)
    out = np.zeros((n, 5, NDIR, len(RAIOS)), np.uint8)
    passo = 360.0 / NDIR
    for i0 in range(0, n, bloco):
        P = pontos[i0:i0 + bloco].astype(np.float32)
        M = mascara[i0:i0 + bloco]
        b = len(P)
        az = np.degrees(np.arctan2(P[..., 0], P[..., 1])) % 360
        a = ((np.floor(az / passo) + 1) % NDIR).astype(np.int64)        # célula a cobre [(a−1)·passo, a·passo)
        r = np.clip(np.searchsorted(BORDAS, np.hypot(P[..., 0], P[..., 1]), side="right") - 1, 0, len(RAIOS) - 1)
        cel = a * len(RAIOS) + r                                       # [b,128]
        lin = np.repeat(np.arange(b)[:, None], P.shape[1], 1)
        memb = M & (P[..., 9] > 0.5)
        nmem = M & ~(P[..., 9] > 0.5)
        rec = memb & (P[..., 10] > 0.5)
        C = NDIR * len(RAIOS)
        def soma(mask, val=None):
            g = np.zeros((b, C), np.float32)
            np.add.at(g, (lin[mask], cel[mask]), 1.0 if val is None else val[mask])
            return g
        nm = soma(memb)
        idade = soma(memb, P[..., 2]) / np.maximum(nm, 1)
        frp = np.zeros((b, C), np.float32)
        np.maximum.at(frp, (lin[memb], cel[memb]), np.maximum(P[..., 3][memb], 0))
        canais = [np.log1p(nm) / np.log1p(30) * 9, np.log1p(soma(rec)) / np.log1p(30) * 9, np.clip(idade, 0, 9),
                  np.clip(frp, 0, 9), np.log1p(soma(nmem)) / np.log1p(30) * 9]
        out[i0:i0 + bloco] = np.clip(np.stack(canais, 1), 0, 9).round().astype(np.uint8).reshape(b, 5, NDIR, len(RAIOS))
    return out
