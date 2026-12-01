# Experiment configs

Each YAML here is one model. Train one seed with `python -m fogo.treino fila/<name>.yaml --semente 0`, or a list of
runs with `python -m fogo.fila --ordem <file>` (one `<yaml> <seed>` per line; runs with a failure marker in
`resultados/falhas/` are skipped).

| key | meaning |
|---|---|
| `id` | run name; predictions go to `resultados/preds/B8_<id>_s<seed>.parquet` |
| `tarefa` | task; `B` = sector of the advance in the next 24 h |
| `ramos` | input branches: `pontos` (detection cloud), `viz` (2 × 8 × 14 neighbourhood series), `mapa` (polar land-use grid) |
| `pontos_tipo` | encoder of the cloud: `set` (Set Transformer) or `edge` (graph convolution) |
| `polar` | detection coordinates in polar form around the unit |
| `rel_ang` | sector frame of reference: each sector node sees the unit rotated so that its sector is north |
| `lam_csl`, `csl_sigma` | weight and width (in sectors) of the smoothed circular label |
| `ema` | decay of the exponential moving average of the weights (evaluation and checkpoint use the average) |
| `sem_setor` | ablation: zero the per-sector land-use fractions and forest-edge distance |
| `h` | hidden width |
| `lr`, `wd` | AdamW learning rate (one-cycle schedule) and weight decay |
| `epocas`, `paciencia` | maximum epochs and early-stopping patience on validation |
| `cap_linhas` | maximum rows per batch (whole days are packed together); env `FOGO_CAP_LINHAS` overrides it on GPUs with less memory |
| `conjunto` | dataset variant; `estrito` = inputs closed at 03:00 |

| file | role |
|---|---|
| `Br_set_viz_polar_mapa.yaml` | the paper's model (PolarSet-C8) |
| `Br_set_viz_polar_mapa_sig05ema.yaml` | v2, for deployment |
| `Br_set_viz_polar_mapa_sig04ema.yaml` | v2.1 candidate |
| `Br_set_viz_polar.yaml` | ablation: no polar grid |
| `B_pt.yaml`, `Br_pt.yaml` | ablation: detection cloud only, without and with the sector frame |
| `Br_set_viz_polar_mapa_semsetor.yaml` | ablation: no per-sector land use |
