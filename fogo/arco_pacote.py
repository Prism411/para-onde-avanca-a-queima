"""Aumento de dados — passo 4: monta a estrutura de pacote do arco (data/focos com unidade_ao_chegar, linhagem,
evento_dia, setor alvo) a partir da saída do replay, para o construtor de cache. Uso: python -m fogo.arco_pacote"""
import shutil

import pandas as pd

import sys

from fogo.dados import RAIZ

ARCO = RAIZ / "dados" / (sys.argv[1] if len(sys.argv) > 1 else "arco")
P = ARCO / "painel"
D = ARCO / "pacote" / "data"
(D / "focos").mkdir(parents=True, exist_ok=True)
(D / "evento_dia").mkdir(parents=True, exist_ok=True)
fo = pd.read_parquet(ARCO / "focos_validados.parquet")
pa = pd.read_parquet(P / "focos_papel.parquet").rename(columns={"foco_id": "id"})
fo = fo.merge(pa[["id", "unidade_ao_chegar"]], on="id", how="left")
fo.to_parquet(D / "focos" / "part.parquet")
shutil.copy(P / "linhagem.parquet", D / "linhagem.parquet")
pd.read_parquet(P / "evento_dia_nucleo.parquet").to_parquet(D / "evento_dia" / "part.parquet")
shutil.copy(P / "evento_dia_setor_alvo.parquet", D / "evento_dia_setor_alvo.parquet")
print("ok", len(fo), "focos;", fo["unidade_ao_chegar"].notna().mean())
