# Changelog

## Unreleased
- v2 config (`fila/Br_set_viz_polar_mapa_sig05ema.yaml`): circular label σ 0.5 and weight EMA 0.998; NLL −0.020 on
  validation 2024, −0.031 on test 2025 and −0.037 on 2026.
- v2.1 candidate (`_sig04ema`), to be confirmed on the 2026 season.
- `sem_setor` ablation option in training and its config.
- Evaluation scripts `fogo/t82_avaliar.py` and `fogo/t86_avaliar.py` (validation only).
- `fila/README.md` documenting the config keys; `CITATION.cff`.
- Config tests (`tests/`) running on GitHub Actions.
- Dependencies pinned to the versions used in training.

## 1.0.0 · 2026-11-30
- Code of the paper: data cache as of 03:00, leakage test, LightGBM baseline, the sector network and the paper's
  numbers and figures.
- Paper PDF in `artigo/`, figures with English labels and TikZ sources, video presentation linked in the README.
