"""Consome fila/ordem.txt (linhas: <yaml> <semente>), pula o que já está no registro, roda cada treino num
subprocesso (um OOM não derruba a fila). Uso: python -m fogo.fila [--ordem fila/ordem.txt]"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[1]


def feitos():
    arq = RAIZ / "resultados" / "registro.csv"
    if not arq.exists():
        return set()
    with open(arq) as f:
        return {(r["id"], int(r["semente"])) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ordem", type=Path, default=RAIZ / "fila" / "ordem.txt")
    a = ap.parse_args()
    log = RAIZ / "resultados" / "fila.log"
    log.parent.mkdir(exist_ok=True)
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    while True:
        linhas = [l.split() for l in a.ordem.read_text().splitlines() if l.strip() and not l.startswith("#")]
        pend = [(c, int(s)) for c, s in linhas
                if (yaml.safe_load((RAIZ / c).read_text())["id"], int(s)) not in feitos()
                and not (RAIZ / "resultados" / "falhas" / f"{Path(c).stem}_s{s}.txt").exists()]
        if not pend:
            break
        c, s = pend[0]
        t0 = time.time()
        with open(log, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} INICIO {c} s{s}\n")
        p = subprocess.run([sys.executable, "-m", "fogo.treino", c, "--semente", str(s)], cwd=RAIZ, env=env,
                           capture_output=True, text=True)
        with open(log, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} FIM {c} s{s} rc={p.returncode} {time.time()-t0:.0f}s\n")
        if p.returncode != 0:
            (RAIZ / "resultados" / "falhas").mkdir(exist_ok=True)
            (RAIZ / "resultados" / "falhas" / f"{Path(c).stem}_s{s}.txt").write_text(p.stdout[-5000:] + p.stderr[-5000:])


if __name__ == "__main__":
    main()
