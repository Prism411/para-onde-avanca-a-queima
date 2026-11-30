"""Aumento de dados: baixa focos VIIRS (arquivo padrão *_SP) da API de área do NASA FIRMS (público, gratuito) numa caixa
maior que Rondônia, só em anos de TREINO (para não vazar para validação/teste). A chave vem do .env do datahub e nunca
é impressa nem gravada. Uso: python -m fogo.firms --caixa -74,-15,-56,-5 --ini 2021-01-01 --fim 2023-12-31"""
from __future__ import annotations

import argparse
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

from fogo.dados import RAIZ

API = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
def chave() -> str:
    """NASA_FIRMS_TOKEN do ambiente ou de um arquivo .env indicado em FOGO_ENV_FILE (nunca impresso nem gravado)."""
    import os
    if os.environ.get("NASA_FIRMS_TOKEN"):
        return os.environ["NASA_FIRMS_TOKEN"]
    env = os.environ.get("FOGO_ENV_FILE")
    if env:
        for linha in Path(env).read_text().splitlines():
            if linha.startswith("NASA_FIRMS_TOKEN="):
                return linha.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("defina NASA_FIRMS_TOKEN (chave gratuita em https://firms.modaps.eosdis.nasa.gov/api/map_key/)")


def baixar(k, fonte, caixa, d, dias, destino: Path):
    alvo = destino / fonte / f"{d.isoformat()}.csv"
    if alvo.exists() and alvo.read_text()[:8] == "latitude":
        return 0
    url = f"{API}/{k}/{fonte}/{caixa}/{dias}/{d.isoformat()}"
    for t in range(6):
        try:
            txt = urllib.request.urlopen(url, timeout=180).read().decode()
            if txt.startswith("latitude"):
                alvo.parent.mkdir(parents=True, exist_ok=True)
                alvo.write_text(txt)
                return txt.count("\n") - 1
        except Exception:  # noqa: BLE001  (a URL tem a chave: não registrar a exceção)
            pass
        time.sleep(min(300, 15 * 2 ** t))
    raise RuntimeError(f"FIRMS {fonte} {d}: falhou")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caixa", default="-74,-15,-56,-5")
    ap.add_argument("--ini", default="2021-01-01")
    ap.add_argument("--fim", default="2023-12-31")
    ap.add_argument("--fontes", nargs="+", default=["VIIRS_SNPP_SP", "VIIRS_NOAA20_SP"])
    ap.add_argument("--saida", type=Path, default=RAIZ / "dados" / "firms_arco")
    a = ap.parse_args()
    k = chave()
    ini, fim = date.fromisoformat(a.ini), date.fromisoformat(a.fim)
    tarefas = []
    for fonte in a.fontes:
        d = ini
        while d <= fim:
            dias = min(5, (fim - d).days + 1)
            tarefas.append((fonte, d, dias))
            d += timedelta(days=dias)
    tot = 0
    # a chave é a MESMA do focos_job de produção: um pedido por vez, com pausa, para não esgotar a cota
    for x in tarefas:
        tot += baixar(k, x[0], a.caixa, x[1], x[2], a.saida)
        time.sleep(1.0)
    print(f"{len(tarefas)} pedidos, {tot} focos novos baixados")


if __name__ == "__main__":
    main()
