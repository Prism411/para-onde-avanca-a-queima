"""Aumento de dados — passo 2: CSVs do FIRMS (arco oeste, 2021–2023) → focos no formato que o replay do FOGO-RO lê.
Hora: FIRMS em UTC → PVH (UTC−4, como o pacote). Colunas territoriais (UC, TI, CAR, PMIF) ficam vazias/False: não
existem fora de RO e o modelo de pré-treino não as usa. Uso: python -m fogo.arco"""
from pathlib import Path

import numpy as np
import pandas as pd

from fogo.dados import RAIZ

import sys

NOME = sys.argv[1] if len(sys.argv) > 1 else "arco"      # arco (oeste) | leste
ENT = RAIZ / "dados" / f"firms_{NOME}"
SAI = RAIZ / "dados" / NOME / "focos_validados.parquet"
SAT = {"N": "SNPP", "1": "NOAA20", "N20": "NOAA20", "N21": "NOAA21"}
CONF = {"l": "baixa", "n": "normal", "h": "alta"}


def main():
    dfs = [pd.read_csv(f) for f in sorted(ENT.glob("*/*.csv"))]
    f = pd.concat([d for d in dfs if len(d)], ignore_index=True)
    hhmm = f["acq_time"].astype(int)
    utc = pd.to_datetime(f["acq_date"]) + pd.to_timedelta(hhmm // 100, "h") + pd.to_timedelta(hhmm % 100, "min")
    out = pd.DataFrame({
        "datetime": (utc - pd.Timedelta(hours=4)).astype("datetime64[s]"),
        "latitude": f["latitude"].astype(float), "longitude": f["longitude"].astype(float),
        "satellite": f["satellite"].astype(str).map(SAT).fillna("SNPP"), "instrument": "VIIRS",
        "confidence": f["confidence"].astype(str).str.lower().map(CONF).fillna("normal"),
        "frp": f["frp"].astype(float), "bright_ti4": f["bright_ti4"].astype(float),
        "scan": f["scan"].astype(float), "track": f["track"].astype(float),
        "daynight": f["daynight"].astype(str),
    })
    out = out.drop_duplicates(["datetime", "latitude", "longitude", "satellite"]).reset_index(drop=True)
    # dentro da caixa de RO + 50 km do pacote original? (para separar depois, se quiser)
    out["em_ro"] = (out["longitude"].between(-67.9, -58.8) & out["latitude"].between(-14.6, -6.9))
    for c in ("uc_federal", "uc_estadual", "uc_municipal", "terra_indigena"):
        out[c] = pd.Series([None] * len(out), dtype="object")
    out["em_car"] = False
    out["em_pmif"] = False
    out["clusterizado_temporal"] = False
    out["id"] = [f"{NOME}{i:08d}" for i in range(len(out))]
    SAI.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(SAI)
    print(len(out), "focos;", out["datetime"].min(), "→", out["datetime"].max(), out["satellite"].value_counts().to_dict())


if __name__ == "__main__":
    main()
