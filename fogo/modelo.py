"""FOGO-STGNN: ramos de nuvem de focos, passagens, vizinhança e grafo do dia; cabeças A (binária) e B (8 setores)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

from fogo.cache import F_PS, F_PT


def mlp(*d, drop=0.1):
    camadas = []
    for a, b in zip(d[:-1], d[1:]):
        camadas += [nn.Linear(a, b), nn.GELU(), nn.Dropout(drop)]
    return nn.Sequential(*camadas[:-2]) if len(d) > 1 else nn.Identity()


class RamoPontos(nn.Module):
    """EdgeConv denso (k-NN no plano dx,dy) + MLP por ponto; devolve o pooling global e o pooling por setor."""

    def __init__(self, h=64, k=8, tipo="edge", polar=False, camadas=2):
        super().__init__()
        self.k = k
        self.tipo = tipo
        self.polar = polar
        if tipo == "set":   # Set Transformer simples: autoatenção entre os focos (com máscara)
            camada = nn.TransformerEncoderLayer(h, 4, 2 * h, dropout=0.1, batch_first=True, norm_first=True)
            self.atn = nn.TransformerEncoder(camada, camadas)
        # escala das entradas do ponto: dx dy (km) idade (d) logfrp sat3 noite scan track conf membro frente
        self.register_buffer("escala", torch.tensor([.2, .2, .15, .3, 1, 1, 1, 1, 2, 2, 1, 1, 1.]))
        self.ponto = mlp(F_PT + (3 if polar else 0), h, h)
        self.aresta = mlp(2 * h + 3, h, h)
        self.att = nn.Linear(h, 1)

    def forward(self, p, m):
        # p [B,P,F] m [B,P]
        xy = p[..., :2]
        ent = p * self.escala
        if self.polar:   # distância (/5 km) e direção unitária a partir da frente
            r = xy.norm(dim=-1, keepdim=True)
            ent = torch.cat([ent, r / 5.0, xy / r.clamp(min=1e-3)], -1)
        h = self.ponto(ent)
        if self.tipo == "set":
            vazio = ~m.any(1)
            mk = m.clone()
            mk[vazio, 0] = True                                     # evita linha toda mascarada
            if self.training and h.shape[0] > 256:   # checkpoint em blocos: dias de pico cabem na GPU
                from torch.utils.checkpoint import checkpoint
                h = torch.cat([checkpoint(lambda a, b: self.atn(a, src_key_padding_mask=b), h[i:i + 256], ~mk[i:i + 256],
                                          use_reentrant=False) for i in range(0, h.shape[0], 256)])
            else:
                h = self.atn(h, src_key_padding_mask=~mk)
            return self._pool(h, xy, m)
        d = torch.cdist(xy, xy)
        d = d.float().masked_fill(~m[:, None, :], 1e4)
        k = min(self.k, p.shape[1])
        dk, j = d.topk(k, dim=-1, largest=False)                     # [B,P,k]
        hj = torch.gather(h.unsqueeze(1).expand(-1, h.shape[1], -1, -1), 2,
                          j.unsqueeze(-1).expand(-1, -1, -1, h.shape[-1]))
        rel = torch.gather(xy.unsqueeze(1).expand(-1, xy.shape[1], -1, -1), 2,
                           j.unsqueeze(-1).expand(-1, -1, -1, 2)) - xy.unsqueeze(2)
        ok = (dk < 5e3).float().unsqueeze(-1)
        e = self.aresta(torch.cat([h.unsqueeze(2).expand_as(hj), hj - h.unsqueeze(2), rel,
                                   dk.clamp(max=50).unsqueeze(-1)], -1))
        h = h + (e * ok).amax(2)                                     # max sobre vizinhos
        return self._pool(h, xy, m)

    def _pool(self, h, xy, m):
        a = self.att(h).float().squeeze(-1).masked_fill(~m, -1e4)
        w = torch.softmax(a, -1) * m.float()
        glob = torch.einsum("bp,bph->bh", w, h.float())
        # pooling por setor (azimute de cada ponto a partir da frente)
        az = torch.rad2deg(torch.atan2(xy[..., 0], xy[..., 1])) % 360
        sec = (((az + 22.5) % 360) // 45).long().clamp(0, 7)
        oh = F.one_hot(sec, 8).float() * m.float().unsqueeze(-1)    # [B,P,8]
        ws = torch.exp(a - a.amax(1, keepdim=True)).unsqueeze(-1) * oh
        ws = ws / ws.sum(1, keepdim=True).clamp(min=1e-6)
        por_setor = torch.einsum("bps,bph->bsh", ws, h.float())              # [B,8,h]
        return glob, por_setor


class RamoPassagens(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.gru = nn.GRU(F_PS, h, batch_first=True)

    def forward(self, s):
        _, hn = self.gru(s)
        return hn[-1]


class RamoVizinhanca(nn.Module):
    """[B,2,8,14] -> conv circular nos setores + conv no tempo; devolve global e por setor."""

    def __init__(self, h=32):
        super().__init__()
        self.c1 = nn.Conv2d(2, h, (3, 3), padding=(0, 1))
        self.c2 = nn.Conv2d(h, h, (3, 3), padding=(0, 1))
        self.h = h

    @staticmethod
    def circ(x):
        return torch.cat([x[:, :, -1:], x, x[:, :, :1]], 2)

    def forward(self, v):
        x = F.gelu(self.c1(self.circ(v)))
        x = F.gelu(self.c2(self.circ(x)))                            # [B,h,8,14]
        por_setor = x.mean(-1).transpose(1, 2)                       # [B,8,h]
        return por_setor.mean(1), por_setor


class RamoMapa(nn.Module):
    """Mapa polar [B,6,16 direções,8 raios] -> conv (circular nas direções) -> global e por setor (pares de direções)."""

    def __init__(self, h=32, canais=6, atencao=False):
        super().__init__()
        self.c1 = nn.Conv2d(canais, h, (3, 3), padding=(0, 1))
        self.c2 = nn.Conv2d(h, h, (3, 3), padding=(0, 1))
        self.atencao = atencao
        if atencao:                       # A6: cada setor pondera TODAS as células por atenção (viés pelo ângulo relativo)
            self.chave = nn.Conv2d(h, 1, 1)
            self.vies = nn.Parameter(torch.zeros(16, 8))     # [direção relativa ao setor, raio]

    @staticmethod
    def circ(x):
        return torch.cat([x[:, :, -1:], x, x[:, :, :1]], 2)

    def forward(self, m):
        x = F.gelu(self.c1(self.circ(m)))
        x = F.gelu(self.c2(self.circ(x)))                            # [B,h,16,8]
        if self.atencao and x.shape[2] == 16:
            B, H, D, R = x.shape
            k = self.chave(x)[:, 0]                                  # [B,16,8]
            setores = []
            for s in range(8):                                       # setor s centrado nas direções 2s, 2s+1
                vies = torch.roll(self.vies, 2 * s, 0)               # direção relativa → mesma tabela para todo setor
                w = torch.softmax((k + vies).reshape(B, -1), -1)     # [B,128]
                setores.append(torch.einsum("bc,bhc->bh", w, x.reshape(B, H, -1)))
            por_setor = torch.stack(setores, 1)                      # [B,8,h]
            return por_setor.mean(1), por_setor
        x = x.mean(-1)                                               # [B,h,D] (D = 16 ou 32 direções)
        por_setor = x.view(x.shape[0], x.shape[1], 8, x.shape[-1] // 8).mean(-1).transpose(1, 2)   # [B,8,h]
        return por_setor.mean(1), por_setor


class FogoSTGNN(nn.Module):
    def __init__(self, n_painel, n_setor, cfg, ang_idx=()):
        super().__init__()
        self.cfg = cfg
        self.ang_idx = list(ang_idx)          # pares (i_sen, i_cos) de ângulos do painel
        self.register_buffer("theta", torch.deg2rad(torch.arange(8) * 45.0))
        h = cfg.get("h", 128)
        self.usa = set(cfg.get("ramos", ["pontos", "passagens", "viz", "grafo"]))
        self.painel = mlp(n_painel, h, h)
        d = h
        if "pontos" in self.usa:
            hp = cfg.get("pontos_h", 64)
            self.pontos = RamoPontos(hp, tipo=cfg.get("pontos_tipo", "edge"), polar=cfg.get("polar", False),
                                     camadas=cfg.get("set_camadas", 2))
            d += hp
        if "passagens" in self.usa:
            self.passagens = RamoPassagens(64)
            d += 64
        if "viz" in self.usa:
            self.viz = RamoVizinhanca(32)
            d += 32
        if "mapa" in self.usa:
            self.mapa = RamoMapa(32, canais=6 + (4 if cfg.get("mapa_hist") else 0) + (6 if cfg.get("mapa_duplo") else 0)
                                   + (5 if cfg.get("fusao_precoce") else 0), atencao=bool(cfg.get("mapa_atencao")))
            d += 32
        if cfg.get("logit_externo"):
            d += 1
        self.fusao = mlp(d, h, h)
        if "grafo" in self.usa:
            self.g1 = GATv2Conv(h, h // 4, heads=4, edge_dim=4, add_self_loops=True)
            self.g2 = GATv2Conv(h, h // 4, heads=4, edge_dim=4, add_self_loops=True)
            self.norm = nn.LayerNorm(h)
        self.tarefa = cfg["tarefa"]
        if self.tarefa == "A":
            self.cab = mlp(h, h, 2 if cfg.get("aux72") else 1)
        else:
            ds = n_setor + h
            if "pontos" in self.usa:
                ds += cfg.get("pontos_h", 64)
            if "viz" in self.usa:
                ds += 32
            if "mapa" in self.usa:
                ds += 32
            if cfg.get("norte"):
                self.emb_setor = nn.Embedding(8, 16)
                ds += 16
            if cfg.get("prior_externo"):
                ds += 1
            if cfg.get("rel_ang"):
                ds += 2 * len(self.ang_idx) + 2 * 4
            self.setor_mlp = mlp(ds, h, h)
            self.circ1 = nn.Conv1d(h, h, 3)
            self.circ2 = nn.Conv1d(h, 2, 3)   # canal 0: multirrótulo; canal 1: softmax (CSL)
            K = int(cfg.get("especialistas", 0))
            if K > 1:                         # T55: cabeças especialistas + seletor pelo contexto da unidade
                self.esp1 = nn.ModuleList([nn.Conv1d(h, h, 3) for _ in range(K)])
                self.esp2 = nn.ModuleList([nn.Conv1d(h, 2, 3) for _ in range(K)])
                self.seletor = nn.Sequential(nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, K))
            if cfg.get("mag"):                # H21: magnitude do deslocamento (log1p km), invariante à rotação
                self.mag = mlp(h, h // 2, 1)
            if cfg.get("cabeca") == "vm":     # mistura de von Mises (K componentes), equivariante
                K = cfg.get("vm_k", 3)
                self.vm_w = nn.Conv1d(h, K, 3)
                self.vm_kappa = nn.Linear(h, K)
                self.vm_pi = nn.Linear(h, K)
                ang = torch.deg2rad(torch.arange(0, 360, 5.0))             # 72 bins de 5°
                self.register_buffer("vm_bins", ang)

    def codificar(self, b):
        z = [self.painel(b["painel"])]
        ps = vs = None
        if "pontos" in self.usa:
            g, ps = self.pontos(b["pontos"], b["mascara"])
            z.append(g)
        if "passagens" in self.usa:
            z.append(self.passagens(b["passagens"]))
        if "viz" in self.usa:
            g, vs = self.viz(b["viz"])
            z.append(g)
        ms = None
        if "mapa" in self.usa:
            g, ms = self.mapa(b["mapa"])
            z.append(g)
        self._ms = ms
        if self.cfg.get("logit_externo"):
            z.append(b["logit_ext"].unsqueeze(-1))
        h = self.fusao(torch.cat(z, -1))
        if "grafo" in self.usa and b["arestas"].shape[1] > 0:
            h = self.norm(h + F.gelu(self.g1(h, b["arestas"], b["attr_arestas"])))
            h = self.norm(h + F.gelu(self.g2(h, b["arestas"], b["attr_arestas"])))
        return h, ps, vs

    def relativos(self, b, sel):
        """Ângulos e vetores globais no referencial de cada setor k (centro θ_k): cos/sen(α − θ_k) e as
        componentes radial/tangencial dos deslocamentos das 4 últimas passagens. Mantém a equivariância C8."""
        th = self.theta.view(1, 8)
        ct, st = torch.cos(th), torch.sin(th)
        P = b["painel"][sel]
        f = []
        for i, j in self.ang_idx:
            sa, ca = P[:, i:i + 1], P[:, j:j + 1]
            f += [ca * ct + sa * st, sa * ct - ca * st]
        ps = b["passagens"][sel][:, -4:]                              # [n,4,F]
        dx, dy = ps[..., 3:4], ps[..., 4:5]                           # [n,4,1]
        rad = (dx * st.unsqueeze(0) + dy * ct.unsqueeze(0)) / 5.0     # [n,4,8]
        tan = (dx * ct.unsqueeze(0) - dy * st.unsqueeze(0)) / 5.0
        out = torch.cat([torch.stack(f, -1) if f else P.new_zeros(P.shape[0], 8, 0),
                         rad.transpose(1, 2), tan.transpose(1, 2)], -1)
        return out

    @staticmethod
    def pad_circ(x):
        return torch.cat([x[..., -1:], x, x[..., :1]], -1)

    def forward(self, b):
        h, ps, vs = self.codificar(b)
        if self.tarefa == "A":
            o = self.cab(h)
            return o + b["logit_ext"].unsqueeze(-1) if self.cfg.get("logit_externo") else o
        sel = b["sel"]                                               # linhas com perda/saída (com toque)
        h, n = h[sel], int(sel.sum()) if sel.dtype == torch.bool else len(sel)
        partes = [b["setor"][sel], h.unsqueeze(1).expand(-1, 8, -1)]
        if ps is not None:
            partes.append(ps[sel])
        if vs is not None:
            partes.append(vs[sel])
        if getattr(self, "_ms", None) is not None:
            partes.append(self._ms[sel])
        if self.cfg.get("norte"):
            partes.append(self.emb_setor.weight.unsqueeze(0).expand(h.shape[0], -1, -1))
        if self.cfg.get("prior_externo"):
            partes.append(b["prior_ext"][sel].unsqueeze(-1))
        if self.cfg.get("rel_ang"):
            partes.append(self.relativos(b, sel))
        x = self.setor_mlp(torch.cat(partes, -1)).transpose(1, 2)    # [n,h,8]
        if hasattr(self, "esp1"):
            g = torch.softmax(self.seletor(h.float()), -1)            # [n,K] pelo embedding da unidade
            self._gate = g
            saidas = []
            for c1, c2 in zip(self.esp1, self.esp2):
                y = F.gelu(c1(self.pad_circ(x)))
                saidas.append(c2(self.pad_circ(y)).float())
            x = torch.einsum("nk,nkcs->ncs", g, torch.stack(saidas, 1))
            if self.cfg.get("prior_externo"):
                x = x + b["prior_ext"][sel].unsqueeze(1)
            return x[:, 0], x[:, 1]
        x = F.gelu(self.circ1(self.pad_circ(x)))
        feat = x
        if self.cfg.get("mag"):
            self._mag = self.mag(feat.float().mean(-1)).squeeze(-1)
        x = self.circ2(self.pad_circ(x))                             # [n,2,8]
        if self.cfg.get("cabeca") == "vm":
            w = torch.softmax(self.vm_w(self.pad_circ(feat)).float(), -1)          # [n,K,8]
            th = self.theta.view(1, 1, 8)
            mu = torch.atan2((w * torch.sin(th)).sum(-1), (w * torch.cos(th)).sum(-1))  # [n,K] rad (0 = norte)
            inv = feat.float().mean(-1)
            kappa = F.softplus(self.vm_kappa(inv)) + 0.05
            logpi = torch.log_softmax(self.vm_pi(inv), -1)
            self._vm = (mu, kappa, logpi)
            # densidade nos 72 bins -> probabilidade por setor (bins de 5° somados por octante)
            b = self.vm_bins.view(1, 1, -1)
            logd = (kappa.unsqueeze(-1) * torch.cos(b - mu.unsqueeze(-1)) - torch.log(2 * torch.pi * torch.special.i0e(kappa)).unsqueeze(-1)
                    - kappa.unsqueeze(-1))
            dens = torch.logsumexp(logpi.unsqueeze(-1) + logd, 1).exp()            # [n,72]
            setor_bin = (((torch.rad2deg(self.vm_bins) + 22.5) % 360) // 45).long()
            p8 = torch.zeros(dens.shape[0], 8, device=dens.device).index_add_(1, setor_bin, dens)
            p8 = p8 / p8.sum(1, keepdim=True)
            x = torch.stack([x[:, 0].float(), torch.log(p8.clamp(min=1e-9))], 1)
        if self.cfg.get("prior_externo"):                            # resíduo sobre a árvore
            x = x + b["prior_ext"][sel].unsqueeze(1)
        return x[:, 0], x[:, 1]
