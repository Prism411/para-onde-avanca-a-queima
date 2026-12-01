"""Every config in fila/ parses, has a unique id equal to its file name and uses only known keys."""
from pathlib import Path

import yaml

FILA = Path(__file__).resolve().parents[1] / "fila"
CHAVES = {"id", "tarefa", "ramos", "pontos_tipo", "polar", "rel_ang", "lam_csl", "csl_sigma", "ema", "sem_setor",
          "h", "lr", "wd", "epocas", "paciencia", "cap_linhas", "conjunto"}
RAMOS = {"pontos", "viz", "mapa"}


def configs():
    return sorted(FILA.glob("*.yaml"))


def test_ha_configs():
    assert configs()


def test_id_igual_ao_arquivo():
    for f in configs():
        assert yaml.safe_load(f.read_text())["id"] == f.stem, f.name


def test_chaves_e_ramos_conhecidos():
    for f in configs():
        cfg = yaml.safe_load(f.read_text())
        assert set(cfg) <= CHAVES, (f.name, set(cfg) - CHAVES)
        assert set(cfg["ramos"]) <= RAMOS, f.name
        assert 0 < cfg.get("ema", 0.5) < 1, f.name
