"""Gera o pacote compacto (estrito) para a origem móvel no Nitro: painel, features feitas à mão, setores e alvos."""
import numpy as np
import pandas as pd

from fogo.dados import CACHE, carregar, feats_feitas_a_mao

d = carregar("estrito")
H = feats_feitas_a_mao(d)
df = pd.concat([d.painel.add_prefix("pn__"), H.add_prefix("hm__"),
                pd.DataFrame(d.setor.reshape(len(H), -1), columns=[f"st__{k}_{j}" for k in range(8)
                                                                   for j in range(d.setor.shape[-1])])], axis=1)
df["dia_operacional"] = d.idx["dia_operacional"].to_numpy()
df["ano_linhagem"] = d.ano_linhagem.astype(int)
df["grupo"] = d.grupo
df["aval_ok"] = d.aval_ok
df["y_toque24"] = d.y["toque24"]
df["y_setor8"] = d.y["setor8"]
df["y_az"] = d.y["az"]
df.to_parquet(CACHE / "pacote_nitro.parquet", compression="zstd")
print(df.shape)
