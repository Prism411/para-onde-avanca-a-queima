"""Treino do FOGO-STGNN por configuração YAML. Lotes = dias inteiros (o grafo do dia fica completo).
Uso: python -m fogo.treino fila/A_mlp.yaml [--semente 0]"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from fogo.dados import ANGULOS, RAIZ, VETORES, carregar
from fogo.metricas import metricas_a, metricas_b
from fogo.modelo import FogoSTGNN

RES = RAIZ / "resultados"


class Preparo:
    """Padronização ajustada no treino + tensores na GPU."""

    def __init__(self, d, dev, extras_setor=(), usar_oof=False, mapa=False, mapa_hist=False, mapa_fino=False, mapa_arr=None,
                 fusao_precoce=False, sem_setor=False):
        self.d, self.dev = d, dev
        from fogo.dados import CACHE as _C
        self.mapa = torch.from_numpy(np.load(_C / ("mapa_polar_fino.npy" if mapa_fino else "mapa_polar.npy"))) if mapa else None
        if mapa_arr is not None:                     # mapa já montado (ex.: WorldCover de RO + auxiliares)
            self.mapa = torch.from_numpy(mapa_arr)
        self.mapa_hist = torch.from_numpy(np.load(_C / "polar_hist.npy")) if (mapa and mapa_hist) else None
        if fusao_precoce and self.mapa is not None:  # focos rasterizados na grade polar do mapa (mesma escala 0..9)
            from fogo.raster_pontos import rasterizar
            self.mapa = torch.cat([self.mapa, torch.from_numpy(rasterizar(d.pontos, d.mascara))], 1)
        P = d.painel.copy()
        self.ang_cols = [c for par in ANGULOS + VETORES for c in par if c in P.columns]
        num = [c for c in P.columns if c not in self.ang_cols]
        tr = d.treino_ok
        X = np.array(P[num].to_numpy(np.float64), copy=True)
        sk = pd.DataFrame(X[tr]).skew().to_numpy()
        self.log_cols = np.flatnonzero(np.abs(sk) > 2)
        X[:, self.log_cols] = np.sign(X[:, self.log_cols]) * np.log1p(np.abs(X[:, self.log_cols]))
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        X = np.clip((X - mu) / sd, -10, 10)
        A = np.array(P[self.ang_cols].to_numpy(np.float64), copy=True)
        for c in [c for par in VETORES for c in par if c in self.ang_cols]:
            A[:, self.ang_cols.index(c)] /= 5.0
        self.painel = torch.tensor(np.c_[X, A], dtype=torch.float32)
        self.i_ang = {c: X.shape[1] + i for i, c in enumerate(self.ang_cols)}
        S = d.setor.copy()
        S[..., 9] = np.log1p(S[..., 9])       # distância à borda da floresta
        if sem_setor:                         # T73: sem as frações de uso do solo e a borda por setor
            S[...] = 0.0
        from fogo.dados import CACHE
        for e in extras_setor:                # features por setor extras do cache (historico, vizr...)
            if e == "ponta_ro":               # ponta só nas linhas de RO; arcos com zeros + canal indicador de RO
                import pandas as _pd
                from fogo.ponta import calcular
                n_ro = len(_pd.read_parquet(CACHE / "indice.parquet", columns=["unidade_id"]))
                ex = np.zeros((len(d.pontos), 8, 6), np.float32)
                ex[:n_ro, :, :5] = calcular(d.pontos[:n_ro], d.mascara[:n_ro], tau=1.0)
                ex[:n_ro, :, 5] = 1.0
                S = np.concatenate([S, ex], -1)
                continue
            if e in ("ponta", "ponta_v2", "ponta_dom"):   # calculada da própria nuvem: vale também para os arcos
                from fogo.ponta import calcular
                ex = calcular(d.pontos, d.mascara, tau=24.0 if e == "ponta" else 1.0)
                if e == "ponta_dom":          # padroniza por domínio (RO vem primeiro; arcos depois): tira a mudança de escala
                    import pandas as _pd
                    n_ro = len(_pd.read_parquet(CACHE / "indice.parquet", columns=["unidade_id"]))
                    for dom in (slice(0, n_ro), slice(n_ro, len(ex))):
                        if dom.stop is None or dom.stop > dom.start:
                            bloco = ex[dom].reshape(-1, ex.shape[-1])
                            ex[dom] = (ex[dom] - bloco.mean(0)) / (bloco.std(0) + 1e-6)
            else:
                ex = np.load(CACHE / f"{e}.npy").astype(np.float32)
            S = np.concatenate([S, ex], -1)
        smu = S[tr].reshape(-1, S.shape[-1]).mean(0)
        ssd = S[tr].reshape(-1, S.shape[-1]).std(0) + 1e-6
        self.setor = torch.tensor(np.clip((S - smu) / ssd, -10, 10), dtype=torch.float32)
        self.pontos = torch.from_numpy(d.pontos)
        self.mascara = torch.from_numpy(d.mascara)
        self.passagens = torch.from_numpy(d.passagens)
        self.viz = torch.from_numpy(d.viz)
        # arestas e atributos (distância, rumo, razão de tamanho) a partir das coordenadas cruas da frente
        if d.coords is not None:
            lon, lat = d.coords[:, 0], d.coords[:, 1]
        else:
            lon, lat = d.painel["frente_lon"].to_numpy(), d.painel["frente_lat"].to_numpy()
        s, t = d.arestas
        dx = (lon[s] - lon[t]) * 111.32 * np.cos(np.radians(lat[t]))
        dy = (lat[s] - lat[t]) * 110.57
        dist = np.hypot(dx, dy)
        az = np.arctan2(dx, dy)
        nf = d.painel["n_focos_acum"].to_numpy()
        self.attr = torch.tensor(np.c_[dist / 15.0, np.sin(az), np.cos(az), np.log1p(nf[s]) - np.log1p(nf[t])],
                                 dtype=torch.float32)
        self.ar_src, self.ar_dst = torch.from_numpy(s), torch.from_numpy(t)
        oof = RAIZ / "resultados" / "oof"
        self.logit_ext = torch.from_numpy(np.load(oof / "A.npy")) if usar_oof and (oof / "A.npy").exists() else None
        self.prior_ext = torch.from_numpy(np.load(oof / "B.npy")) if usar_oof and (oof / "B.npy").exists() else None
        ordem = np.argsort(t, kind="stable")
        self.ar_ord = ordem
        self.ar_dst_sorted = t[ordem]
        self.dia = d.dia
        lim = np.flatnonzero(np.diff(d.dia)) + 1
        self.ini = np.r_[0, lim]
        self.fim = np.r_[lim, len(d.dia)]

    def lote(self, dias, rot=0):
        linhas = np.concatenate([np.arange(self.ini[k], self.fim[k]) for k in dias])
        lo = torch.from_numpy(linhas)
        a = np.searchsorted(self.ar_dst_sorted, linhas[0], "left")
        b = np.searchsorted(self.ar_dst_sorted, linhas[-1], "right")
        # dias consecutivos no cache? selecionar arestas cujo destino está em `linhas`
        cand = self.ar_ord[a:b] if len(dias) == 1 or np.all(np.diff(dias) == 1) else None
        if cand is None:
            pos = np.full(len(self.dia), -1)
            pos[linhas] = np.arange(len(linhas))
            ii = np.flatnonzero(np.isin(self.ar_dst_sorted, linhas))
            cand = self.ar_ord[ii]
        else:
            pos = None
        src, dst = self.ar_src[cand].numpy(), self.ar_dst[cand].numpy()
        if pos is None:
            mapa = {v: i for i, v in enumerate(linhas)}
            src_l = np.array([mapa[v] for v in src], np.int64)
            dst_l = np.array([mapa[v] for v in dst], np.int64)
        else:
            src_l, dst_l = pos[src], pos[dst]
        b = {"linhas": linhas,
             "painel": self.painel[lo].clone(), "setor": self.setor[lo].clone(),
             "pontos": self.pontos[lo].float(), "mascara": self.mascara[lo],
             "passagens": self.passagens[lo].float(), "viz": self.viz[lo].float(),
             "arestas": torch.from_numpy(np.stack([src_l, dst_l])).long(), "attr_arestas": self.attr[cand].clone()}
        if self.mapa is not None:
            mp = self.mapa[lo].float() / 9.0
            if self.mapa_hist is not None:
                mp = torch.cat([mp, self.mapa_hist[lo].float() / 3.0], 1)
            b["mapa"] = torch.roll(mp, (mp.shape[2] // 8) * rot, dims=2) if rot else mp   # 45° = D/8 direções
        if self.logit_ext is not None:
            b["logit_ext"] = self.logit_ext[lo].clone()
        if self.prior_ext is not None:
            b["prior_ext"] = torch.roll(self.prior_ext[lo], rot, dims=1) if rot else self.prior_ext[lo].clone()
        if rot:
            self.girar(b, rot)
        return {k: (v.to(self.dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}

    def girar(self, b, k):
        """Aumentação C8: gira tudo 45°·k no sentido horário (setor s -> s+k)."""
        phi = math.radians(45.0 * k)
        c, s = math.cos(phi), math.sin(phi)

        def rot_xy(t, ix, iy):
            x, y = t[..., ix].clone(), t[..., iy].clone()
            t[..., ix] = x * c + y * s
            t[..., iy] = -x * s + y * c

        rot_xy(b["pontos"], 0, 1)
        rot_xy(b["passagens"], 3, 4)
        b["viz"] = torch.roll(b["viz"], k, dims=2)
        b["setor"] = torch.roll(b["setor"], k, dims=1)
        for cs, cc in ANGULOS:
            if cs in self.i_ang:
                i, j = self.i_ang[cs], self.i_ang[cc]
                sn, cn = b["painel"][:, i].clone(), b["painel"][:, j].clone()
                b["painel"][:, i] = sn * c + cn * s
                b["painel"][:, j] = cn * c - sn * s
        for cu, cv in VETORES:
            if cu in self.i_ang:
                rot_xy(b["painel"], self.i_ang[cu], self.i_ang[cv])
        a = b["attr_arestas"]
        sn, cn = a[:, 1].clone(), a[:, 2].clone()
        a[:, 1], a[:, 2] = sn * c + cn * s, cn * c - sn * s


def lotes_por_dia(prep, dias_validos, cap, rng=None):
    dias = np.array(dias_validos)
    if rng is not None:
        dias = rng.permutation(dias)
    else:
        dias = np.sort(dias)
    atual, n = [], 0
    for k in dias:
        tam = prep.fim[k] - prep.ini[k]
        if atual and n + tam > cap:
            yield sorted(atual)
            atual, n = [], 0
        atual.append(k)
        n += tam
    if atual:
        yield sorted(atual)


def rotulo_circular(s, sigma):
    k = torch.arange(8, device=s.device)
    d = (k[None, :] - s[:, None]).abs() % 8
    d = torch.minimum(d, 8 - d).float()
    q = torch.exp(-d ** 2 / (2 * sigma ** 2))
    return q / q.sum(1, keepdim=True)


def rodar(cfg: dict, semente: int, dev="cuda"):
    t0 = time.time()
    torch.manual_seed(semente)
    np.random.seed(semente)
    rng = np.random.default_rng(semente)
    if cfg.get("so_focos"):
        from fogo.so_focos import preparar
        d = preparar(cfg)
    elif cfg.get("arco"):
        from fogo.so_focos import preparar_completo_com_arco
        d = preparar_completo_com_arco(cfg)
    else:
        d = carregar(cfg.get("conjunto", "estrito"), cache=RAIZ / cfg.get("cache", "cache"))
    if cfg.get("ano_teste"):                 # origem móvel: treino <= Y-2, validação Y-1, teste Y (por ano da linhagem)
        import pandas as _pd
        Y = int(cfg["ano_teste"])
        t_obs = (d.idx["dia_operacional"] + _pd.Timedelta(hours=3)).to_numpy()
        lim = np.datetime64(f"{Y - 1}-01-01") - np.timedelta64(72, "h")
        ro = np.arange(len(d.split)) < len(d.ano_linhagem)  # todas as linhas
        aux = d.split == "treino"
        aux = aux & ~d.aval_ok                 # linhas auxiliares (arco) não têm aval_ok
        ano = d.ano_linhagem
        nova = np.full(len(d.split), "fora", dtype=object)
        nova[d.aval_ok & (ano <= Y - 2) & (t_obs < lim)] = "treino"
        nova[d.aval_ok & (ano == Y - 1)] = "validacao"
        nova[d.aval_ok & (ano == Y)] = "teste"
        d.split = nova.astype(str)
        d.treino_ok = ((d.split == "treino") & d.y["def24"]) | (aux & (ano <= Y - 2))
    mapa_arr = None
    if cfg.get("mapa_duplo"):                  # MapBiomas + WorldCover (só RO): 12 canais
        mapa_arr = np.concatenate([np.load(RAIZ / "cache" / "mapa_polar.npy"), np.load(RAIZ / "cache" / "wc_polar.npy")], 1)
    if cfg.get("mapa_wc"):                     # H24: WorldCover na grade polar, RO + auxiliares na ordem de juntar()
        partes = [np.load(RAIZ / "cache" / "wc_polar.npy")]
        aux = cfg.get("arco")
        if aux:
            for nome in (["arco"] if aux is True else list(aux)):
                partes.append(np.load(RAIZ / f"cache_{nome}" / "wc_polar.npy"))
        mapa_arr = np.concatenate(partes)
        assert len(mapa_arr) == len(d.split), (len(mapa_arr), len(d.split))
    prep = Preparo(d, dev, cfg.get("extras_setor", []),
                   usar_oof=bool(cfg.get("logit_externo") or cfg.get("prior_externo")),
                   mapa="mapa" in cfg.get("ramos", []), mapa_hist=bool(cfg.get("mapa_hist")),
                   mapa_fino=bool(cfg.get("mapa_fino")), mapa_arr=mapa_arr, fusao_precoce=bool(cfg.get("fusao_precoce")),
                   sem_setor=bool(cfg.get("sem_setor")))
    tarefa = cfg["tarefa"]
    y24 = torch.tensor(np.nan_to_num(d.y["toque24"], nan=0.0))
    y72 = torch.tensor(np.nan_to_num(d.y["toque72"], nan=0.0))
    if cfg.get("aux10"):                         # cabeça auxiliar = P(≥ 10 focos novos em 24 h) no lugar do toque 72 h
        y72 = torch.tensor((np.nan_to_num(d.y["nfocos"]) >= 10).astype(np.float32))
    s8 = d.y["setor8"]
    dir_ok = ~np.isnan(s8) & (s8 < 8)
    s8t = torch.tensor(np.nan_to_num(s8, nan=0.0)).long()
    ysec = torch.tensor(np.nan_to_num(d.y["setores"], nan=0.0))
    if tarefa == "A":
        alvo_tr = d.treino_ok
    else:
        alvo_tr = d.treino_ok & (d.y["toque24"] == 1)
    val = d.aval_ok & (d.split == "validacao")
    if tarefa == "B":
        val = val & (d.y["toque24"] == 1)
    alvo_tr_t = torch.from_numpy(alvo_tr)
    dias_tr = np.unique(d.dia[alvo_tr])
    dias_va = np.unique(d.dia[val])
    pares = [(prep.i_ang[a], prep.i_ang[c]) for a, c in ANGULOS if a in prep.i_ang]
    modelo = FogoSTGNN(prep.painel.shape[1], prep.setor.shape[-1], cfg, pares).to(dev)
    if cfg.get("iniciar_de"):                     # A4: dois estágios — pesos do estágio 1 (mesma arquitetura)
        sd = torch.load(RES / "pesos" / f"{cfg['iniciar_de']}_s{semente}.pt", map_location=dev)
        print("carregado:", modelo.load_state_dict(sd, strict=False), flush=True)
    for pref in cfg.get("congelar", []):          # ex.: [painel, pontos, viz, mapa, fusao] = codificador
        for n, prm in modelo.named_parameters():
            if n.split(".")[0] == pref:
                prm.requires_grad_(False)
    opt = torch.optim.AdamW([q for q in modelo.parameters() if q.requires_grad], lr=cfg.get("lr", 1e-3),
                            weight_decay=cfg.get("wd", 1e-4))
    import os
    if os.environ.get("FOGO_CAP_LINHAS"):            # máquina com menos VRAM livre: lote menor (fica no registro)
        cfg["cap_linhas"] = int(os.environ["FOGO_CAP_LINHAS"])
    epocas, pac, cap = cfg.get("epocas", 40), cfg.get("paciencia", 6), cfg.get("cap_linhas", 1500)
    passos_ep = sum(1 for _ in lotes_por_dia(prep, dias_tr, cap))
    # o embaralhamento muda o empacotamento dos dias em lotes: folga de 30 % no total de passos
    total_passos = int(epocas * passos_ep * 1.3) + 10
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.get("lr", 1e-3), total_steps=total_passos)
    scaler = torch.amp.GradScaler()
    melhor, melhor_ep, estado = None, -1, None

    def prever(dias, sel_np, tta=False):
        modelo.eval()
        saidas = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for ds in lotes_por_dia(prep, dias, cap):
                b = prep.lote(ds)
                m = sel_np[b["linhas"]]
                if not m.any():
                    continue
                if tarefa == "A":
                    o = modelo(b).float().cpu().numpy()
                    for li, v in zip(b["linhas"][m], o[m]):
                        saidas[li] = v                 # [1] ou [2] logits
                else:
                    rots = range(8) if (tta and cfg.get("tta")) else [0]
                    acc_ml = acc_sm = 0
                    for k in rots:
                        bk = prep.lote(ds, k) if k else b
                        bk["sel"] = torch.from_numpy(m).to(dev)
                        ml, sm = modelo(bk)
                        # desfaz a rotação: setor s girado vira s+k; volta k posições
                        acc_ml = acc_ml + torch.roll(ml.float(), -k, dims=1)
                        acc_sm = acc_sm + torch.log_softmax(torch.roll(sm.float(), -k, dims=1), -1)
                    ml, sm = acc_ml / len(rots), acc_sm / len(rots)
                    mg = modelo._mag.float().cpu().numpy() if cfg.get("mag") else np.zeros(len(ml))
                    for li, a1, a2, a3 in zip(b["linhas"][m], ml.cpu().numpy(), sm.cpu().numpy(), mg):
                        saidas[li] = (a1, a2, a3)
        return saidas

    def avaliar_val(tta=False):
        o = prever(dias_va, val, tta)
        li = np.array(sorted(o))
        if tarefa == "A":
            z = np.array([o[i][0] for i in li])
            return metricas_a(d.y["toque24"][li], 1 / (1 + np.exp(-z))), "auc_pr", True
        ml = np.stack([o[i][0] for i in li])
        sm = np.stack([o[i][1] for i in li])
        ok = dir_ok[li]
        p8 = torch.softmax(torch.tensor(sm[ok]), -1).numpy()
        m = metricas_b(p8, s8[li][ok], d.y["az"][li][ok], 1 / (1 + np.exp(-ml)), d.y["setores"][li])
        chave = cfg.get("parar_por", "nll")             # A4 estágio 1: parar pela tarefa multirrótulo (map_setores)
        return m, chave, chave in ("map_setores", "acerto", "acerto_pm1")

    hist = []
    ema_d = cfg.get("ema")                       # média exponencial dos pesos (avaliação e checkpoint com a média)
    ema = {k: t.detach().clone().float() for k, t in modelo.state_dict().items()} if ema_d else None
    for ep in range(epocas):
        modelo.train()
        perdas = []
        for ds in lotes_por_dia(prep, dias_tr, cap, rng):
            rot = int(rng.integers(0, 8)) if cfg.get("aug_c8") else 0
            b = prep.lote(ds, rot)
            if cfg.get("drop_pontos"):           # aumentação: apaga ao acaso uma fração U(0, drop) dos pontos (passagem perdida)
                mk = b["mascara"]
                fr = torch.rand(mk.shape[0], 1, device=mk.device) * cfg["drop_pontos"]
                nova = mk & (torch.rand(mk.shape, device=mk.device) >= fr)
                vazia = (nova.sum(1) == 0) & mk.any(1)
                nova[vazia] = mk[vazia]
                b["mascara"] = nova
            m = alvo_tr_t[b["linhas"]].to(dev)
            if not m.any():
                continue
            lo = torch.from_numpy(b["linhas"])
            with torch.autocast("cuda", dtype=torch.float16):
                if tarefa == "A":
                    o = modelo(b).float()
                    perda = F.binary_cross_entropy_with_logits(o[m, 0], y24[lo].to(dev)[m])
                    if cfg.get("aux72"):
                        perda = perda + 0.5 * F.binary_cross_entropy_with_logits(o[m, 1], y72[lo].to(dev)[m])
                else:
                    b["sel"] = m
                    ml, sm = modelo(b)
                    ml, sm = ml.float(), sm.float()
                    ys = torch.roll(ysec[lo], rot, dims=1).to(dev)[m]
                    perda = F.binary_cross_entropy_with_logits(ml, ys)
                    dm = torch.from_numpy(dir_ok[b["linhas"]]).to(dev)[m]
                    if cfg.get("mag"):
                        alvo_m = torch.log1p(torch.from_numpy(np.nan_to_num(d.y["desl"][b["linhas"]])).to(dev)[m])
                        perda = perda + cfg.get("lam_mag", 0.3) * F.mse_loss(modelo._mag.float(), alvo_m)
                    if dm.any() and cfg.get("cabeca") == "vm":
                        mu, kappa, logpi = modelo._vm
                        az = torch.deg2rad((torch.from_numpy(d.y["az"][b["linhas"]]).to(dev)[m][dm] + 45.0 * rot) % 360)
                        logd = kappa[dm] * torch.cos(az.unsqueeze(-1) - mu[dm]) - torch.log(2 * torch.pi * torch.special.i0e(kappa[dm])) - kappa[dm]
                        perda = perda + cfg.get("lam_vm", 1.0) * -(torch.logsumexp(logpi[dm] + logd, -1)).mean()
                    elif dm.any() and cfg.get("lam_csl", 1.0) > 0:
                        st = ((s8t[lo].to(dev)[m][dm] + rot) % 8)
                        q = rotulo_circular(st, cfg.get("csl_sigma", 0.8))
                        w = cfg.get("alvo_misto", 0.0)
                        if w > 0:                     # H20: mistura com a distribuição dos setores que receberam focos
                            yd = ys[dm]
                            tot = yd.sum(1, keepdim=True)
                            emp = torch.where(tot > 0, yd / tot.clamp(min=1e-6), q)
                            q = (1 - w) * q + w * emp
                        perda = perda + cfg.get("lam_csl", 1.0) * -(q * F.log_softmax(sm[dm], -1)).sum(1).mean()
                        if cfg.get("lam_emd"):        # T57: EMD² circular (Hou et al. 2016) entre previsão e rótulo suavizado
                            dif = torch.cumsum(torch.softmax(sm[dm].float(), -1) - q, -1)
                            perda = perda + cfg["lam_emd"] * ((dif - dif.mean(-1, keepdim=True)) ** 2).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(perda).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if sched.last_epoch + 1 < total_passos:
                sched.step()
            if ema is not None:
                with torch.no_grad():
                    for k, t in modelo.state_dict().items():
                        if t.dtype.is_floating_point:
                            ema[k].mul_(ema_d).add_(t.float(), alpha=1 - ema_d)
                        else:
                            ema[k].copy_(t)
            perdas.append(perda.item())
        if ema is not None:
            treino_sd = {k: t.detach().clone() for k, t in modelo.state_dict().items()}
            modelo.load_state_dict({k: v.to(treino_sd[k].dtype) for k, v in ema.items()})
        mv, chave, maior = avaliar_val()
        hist.append({"ep": ep, "perda": float(np.mean(perdas)), **{k: round(v, 4) for k, v in mv.items()}})
        print(json.dumps(hist[-1]), flush=True)
        v = mv[chave]
        if melhor is None or (v > melhor if maior else v < melhor):
            melhor, melhor_ep = v, ep
            estado = {k: t.detach().clone() for k, t in modelo.state_dict().items()}
        if ema is not None:
            modelo.load_state_dict(treino_sd)
        if ep - melhor_ep >= pac:
            break
    modelo.load_state_dict(estado)
    if cfg.get("salvar_pesos"):
        (RES / "pesos").mkdir(parents=True, exist_ok=True)
        torch.save(modelo.state_dict(), RES / "pesos" / f"{cfg['id']}_s{semente}.pt")
    # previsões finais (validação, teste, prospectivo) — teste só é LIDO na avaliação final
    rid = f"{cfg['id']}_s{semente}"
    saida = RES / "preds"
    saida.mkdir(parents=True, exist_ok=True)
    sel = d.aval_ok & np.isin(d.split, ["validacao", "teste", "prospectivo"])
    if tarefa == "B":
        sel = sel & (d.y["toque24"] == 1)
    o = prever(np.unique(d.dia[sel]), sel, tta=True)
    li = np.array(sorted(o))
    if tarefa == "A":
        zz = np.array([o[i] for i in li])
        z = zz[:, 0]
        vm = d.split[li] == "validacao"
        T = ajustar_temperatura(z[vm], d.y["toque24"][li][vm])
        cols = {"linha": li, "p": 1 / (1 + np.exp(-z / T)), "p_bruto": 1 / (1 + np.exp(-z))}
        if zz.shape[1] > 1:
            cols["p_aux"] = 1 / (1 + np.exp(-zz[:, 1]))       # toque 72 h ou ≥ 10 focos (aux10)
        pd.DataFrame(cols).to_parquet(saida / f"A_{rid}.parquet")
    else:
        ml = np.stack([o[i][0] for i in li])
        sm = np.stack([o[i][1] for i in li])
        pm = 1 / (1 + np.exp(-ml))
        p8 = torch.softmax(torch.tensor(sm), -1).numpy()
        mag = np.array([o[i][2] for i in li])
        pd.DataFrame({"linha": li, **{f"p{k}": pm[:, k] for k in range(8)}, "mag": mag}).to_parquet(saida / f"BM_{rid}.parquet")
        ok = dir_ok[li]
        pd.DataFrame({"linha": li[ok], **{f"p{k}": p8[ok, k] for k in range(8)}}).to_parquet(saida / f"B8_{rid}.parquet")
    mv, _, _ = avaliar_val(tta=True)
    registrar(cfg, semente, mv, melhor_ep, time.time() - t0, hist)
    return mv


def ajustar_temperatura(z, y):
    zt, yt = torch.tensor(z, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    lt = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([lt], max_iter=100)

    def f():
        opt.zero_grad()
        l = F.binary_cross_entropy_with_logits(zt / torch.exp(lt), yt)
        l.backward()
        return l

    opt.step(f)
    return float(torch.exp(lt))


def registrar(cfg, semente, mv, ep, dur, hist):
    RES.mkdir(exist_ok=True)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ, capture_output=True,
                                text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = "?"
    arq = RES / "registro.csv"
    linha = {"id": cfg["id"], "semente": semente, "tarefa": cfg["tarefa"], "melhor_ep": ep, "dur_s": round(dur),
             "commit": commit, "cfg": json.dumps(cfg, ensure_ascii=False), "val": json.dumps(mv)}
    novo = not arq.exists()
    with open(arq, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linha))
        if novo:
            w.writeheader()
        w.writerow(linha)
    (RES / "hist").mkdir(exist_ok=True)
    (RES / "hist" / f"{cfg['id']}_s{semente}.json").write_text(json.dumps(hist))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg", type=Path)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--epocas", type=int)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.cfg.read_text())
    if a.epocas:
        cfg["epocas"] = a.epocas
    print(rodar(cfg, a.semente))


if __name__ == "__main__":
    main()
