"""Teste de vazamento por injeção: um foco em t_obs + 1 s não pode mudar nenhuma entrada do dia;
o mesmo foco em t_obs (controle positivo) tem que mudar. Uso: python -m fogo.teste_injecao --pacote dados/fogo-ro-v1.1.0"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from fogo.cache import LAEA, Focos, construir_dia, filhos_por_sobrevivente


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pacote", type=Path, required=True)
    pk = ap.parse_args().pacote
    cols = ["datetime", "latitude", "longitude", "satellite", "confidence", "frp", "scan", "track", "daynight",
            "unidade_ao_chegar"]
    fo = pd.read_parquet(pk / "data/focos", columns=cols)
    ch = filhos_por_sobrevivente(pd.read_parquet(pk / "data/linhagem.parquet"))
    ed = pd.read_parquet(pk / "data/evento_dia", columns=["unidade_id", "dia_operacional", "frente_lon", "frente_lat"])
    ed["dia_operacional"] = pd.to_datetime(ed["dia_operacional"])
    tr = Transformer.from_crs("EPSG:4674", LAEA, always_xy=True)
    ed["fx"], ed["fy"] = tr.transform(ed["frente_lon"].to_numpy(), ed["frente_lat"].to_numpy())
    ed["t_obs"] = (ed["dia_operacional"] + pd.Timedelta(hours=3)).to_numpy("datetime64[s]")
    falhas = 0
    for dia in ["2021-02-15", "2022-08-20", "2023-09-05", "2024-09-22", "2025-08-15", "2026-10-21"]:
        g = ed[ed["dia_operacional"] == dia].sort_values("unidade_id").reset_index(drop=True)
        if g.empty:
            continue
        alvo = g.iloc[len(g) // 2]
        base = construir_dia(g, Focos(fo), ch, np.random.default_rng(0))
        res = {}
        for nome, dt in [("t_obs+1s", 1), ("t_obs (controle)", 0)]:
            novo = pd.DataFrame([{"datetime": pd.Timestamp(dia) + pd.Timedelta(hours=3, seconds=dt),
                                  "latitude": alvo["frente_lat"], "longitude": alvo["frente_lon"], "satellite": "SNPP",
                                  "confidence": "alta", "frp": 50.0, "scan": 0.4, "track": 0.4, "daynight": "N",
                                  "unidade_ao_chegar": alvo["unidade_id"]}])
            F2 = Focos(pd.concat([fo, novo], ignore_index=True))
            out = construir_dia(g, F2, ch, np.random.default_rng(0))
            mud = sum(int((np.asarray(a, float) != np.asarray(b, float)).sum()) if a.shape == b.shape else -1
                      for a, b in zip(base, out))
            res[nome] = mud
        ok = res["t_obs+1s"] == 0 and res["t_obs (controle)"] != 0
        falhas += not ok
        print(f"{dia}: {len(g)} unidades; células mudadas {res} -> {'OK' if ok else 'FALHA'}", flush=True)
    print("RESULTADO:", "OK" if falhas == 0 else f"{falhas} FALHAS")


if __name__ == "__main__":
    main()
