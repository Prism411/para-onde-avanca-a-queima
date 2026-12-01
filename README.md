<h1 align="center">🔥 PolarSet-C8</h1>

<p align="center"><b><i>Where is the burn heading?</i></b></p>

<p align="center">
  Forecasting the expansion direction of VIIRS active-fire clusters in Rondônia, Brazil,<br>
  with a sector network and land use on a polar grid
</p>

<p align="center">
  <a href="https://github.com/Prism411/para-onde-avanca-a-queima/actions/workflows/configs.yml"><img alt="configs" src="https://github.com/Prism411/para-onde-avanca-a-queima/actions/workflows/configs.yml/badge.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="LightGBM" src="https://img.shields.io/badge/LightGBM-4.7-2C9F45">
  <img alt="Data" src="https://img.shields.io/badge/active%20fires-VIIRS%20375%20m-F47230">
  <img alt="Land use" src="https://img.shields.io/badge/land%20use-MapBiomas-2E7D4F">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-223550">
</p>

<p align="center">
  Final project for <b>SCC5977 · Machine Learning for Time Series</b> (ICMC-USP, 2026)<br>
  Jáder L. de Souza Gonçalves (ICMC-USP and SEDAM-RO) · advisor: Prof. Diego Furtado Silva (ICMC-USP)<br>
  🎬 <a href="https://youtu.be/0vVRFYJq-Ug">Video presentation (YouTube, in Portuguese)</a> · 📄 <a href="artigo/para-onde-avanca-a-queima.pdf">Paper (PDF, in Portuguese)</a>
</p>

<p align="center">
  <a href="https://youtu.be/0vVRFYJq-Ug"><img src="figuras/video-thumbnail.png" width="640" alt="Video presentation on YouTube"></a>
</p>

---

## 🎯 The problem

At 06:00 local time (UTC−4), for each active burn, predict **which of 8 sectors of 45°** the fire front advances
toward over the next 24 h. The target is circular: missing by a neighbouring sector is less serious than missing by the
opposite one.

<p align="center"><img src="figuras/fig1.png" width="820" alt="A fire unit, its front, the new detections, the displacement and the eight sectors; on the right, the timeline of each example"></p>

- **Active fire:** a point detected by the VIIRS sensor (375 m), with a 400 m circle that absorbs the position uncertainty.
- **Unit:** detections whose circles touch; an isolated detection only opens a unit when another one touches it.
- **Front:** the unit's detections in the 24 h up to 03:00, with centroid $C$; **new detections:** those of the next 24 h.
- **Target:** the sector containing the displacement from $C$ to the centroid of the new detections.

## 🧠 The model: PolarSet-C8

The name combines the three building blocks of the model:

| part of the name | meaning |
|---|---|
| **Polar** | land use read on a **polar grid** around the burn (16 directions × 8 rings) |
| **Set** | the cloud of detections treated as a **set**, with self-attention (as in the Set Transformer) |
| **C8** | the **8 sectors** of 45°, scored with the same weights, following the idea of the cyclic group C8 in group-equivariant networks |

> "C8" names the inspiration: the eight sector nodes share weights and the head is a circular convolution. The network
> as a whole is not rotation-equivariant, because the detection branch uses absolute coordinates; the paper calls it a
> **sector network**.

Instead of asking "where is this burn going?", the network asks eight questions, one per sector, with the **same
weights**: each node looks at the burn as if its own sector were north (the **sector frame of reference**). Three
branches feed the nodes:

<p align="center"><img src="figuras/fig2.png" width="820" alt="Architecture: detection cloud, neighbourhood, polar grid and tabular attributes feed eight sector nodes linked by a circular convolution"></p>

| branch | what it reads |
|---|---|
| **detection cloud** | up to 128 detections, treated as a set (self-attention, as in the Set Transformer) and pooled per sector |
| **neighbourhood** | count and radiative power of detections per sector and per day over the previous 14 days: the time series of each direction (2 × 8 × 14) |
| **polar grid** | MapBiomas land use on 16 directions × 8 rings (0.25 to 4 km), read with circular padding (6 × 16 × 8) |

The nodes also receive the unit's tabular attributes, the same ones given to the LightGBM baseline (including land-use
fractions per sector). The head links the eight nodes in a cycle through a circular convolution, and training uses a
**circular smooth label** (missing by a neighbour costs less) plus a multi-label loss.

<p align="center"><img src="figuras/fig3.png" width="820" alt="Building the polar grid: grid over the map, 3 × 3 window and the unit's tensor"></p>

## 📊 Results

Split by the year each fire lineage starts: training up to 2023, validation 2024 (all model choices), **test 2025**
(main result) and **2026 prospective** (never used for any decision). Network: mean of 5 seeds.

| | sector accuracy | ±1 sector | NLL ↓ | angular error ↓ |
|---|---|---|---|---|
| **Test 2025 · PolarSet-C8** | **25.9 %** | **58.4 %** | **1.903** | **68.3°** |
| Test 2025 · LightGBM | 18.5 % | 48.0 % | 2.016 | 79.6° |
| Test 2025 · climatology | 15.1 % | 41.0 % | 2.075 | 86.0° |
| **2026 · PolarSet-C8** | **31.0 %** | **59.6 %** | **1.870** | **65.0°** |
| 2026 · LightGBM | 20.2 % | 46.5 % | 2.017 | 81.7° |
| chance | 12.5 % | 37.5 % | 2.079 | 90° |

- Gain over LightGBM: **+7.4 pp [+4.7; +10.1]** in 2025 and **+10.8 pp [+8.1; +13.5]** in 2026 (95 % CI, bootstrap over fire lineages).
- Ablations (validation 2024, 5 seeds per arm): the **sector frame of reference** adds +1.2 pp [+0.4; +1.9]; the **polar grid** adds +0.9 pp [+0.1; +1.7] and lowers NLL by 0.019.

<p align="center"><img src="figuras/fig4.png" width="820" alt="Three real examples: polar land-use grid, input detections, predicted probability per sector and true sector"></p>

<p align="center"><img src="figuras/fig5.png" width="760" alt="Accuracy by displacement range and accuracy by quartile of prediction confidence"></p>

Accuracy grows with the actual displacement and with the prediction confidence: on the most confident burns the
network is right much more often, which helps rank the burns of the day.

### After the paper: v2 for deployment

Two training-only changes, chosen on validation 2024, make the probabilities sharper without changing the
architecture: a narrower circular label (**σ = 0.5** sector instead of 0.8) and an exponential moving average of
the weights (**EMA 0.998**). Config: `fila/Br_set_viz_polar_mapa_sig05ema.yaml`.

| Δ v2 − paper model (5 seeds each) | validation 2024 | test 2025 | 2026 |
|---|---|---|---|
| NLL ↓ | −0.020 | −0.031 | −0.037 |

- On the 2025 test, evaluated once after the choice, accuracy also rises by **+1.88 pp [+0.32; +3.49]**.
- A single v2 network is about as good as the 5-seed mean of the paper model, which makes deployment cheaper.
- The paper's numbers above are unchanged: they stay those of the frozen model.
- **v2.1 candidate** (σ = 0.4 + EMA, `fila/Br_set_viz_polar_mapa_sig04ema.yaml`): on validation 2024, NLL a further
  −0.004 [−0.006; −0.002] over v2, accuracy tied (+0.16 pp [−0.29; +0.59]). Kept as a candidate until it is confirmed
  on new data (end of the 2026 fire season).
- The weak spots did not move with v2: **October** (end of the season) and **homogeneous landscapes** (closed
  forest). They call for new information (rain per sector, mapped burned area), not training tweaks.

## 🗂️ Repository layout

| file | what it does |
|---|---|
| `fogo/cache.py` | inputs as of the decision time (03:00): detection cloud, satellite passes, 2 × 8 × 14 neighbourhood |
| `fogo/mapa_polar.py` | polar land-use grid (16 directions × 8 rings, 3 × 3 window) |
| `fogo/teste_injecao.py` | leakage test: a detection after 03:00 must not change any input |
| `fogo/dados.py` | reading the dataset and the cache |
| `fogo/modelo.py` | the sector network (branches, sector nodes, circular head) |
| `fogo/treino.py`, `fogo/fila.py` | training from a YAML in `fila/` and the experiment queue |
| `fogo/lgbm.py` | LightGBM baseline |
| `fogo/metricas.py`, `fogo/numeros_artigo.py` | metrics, lineage bootstrap and the paper's numbers |
| `fogo/fig4_tikz.py` | Figure 4 generated from the predictions |
| `fila/Br_set_viz_polar_mapa.yaml` | the paper's model; `Br_set_viz_polar.yaml` (no polar grid), `B_pt.yaml` and `Br_pt.yaml` (sector-frame ablation) |
| `fila/Br_set_viz_polar_mapa_sig05ema.yaml` | v2 (deployment); `_sig04ema` is the v2.1 candidate, `_semsetor` drops the per-sector land use |
| `fogo/t82_avaliar.py`, `fogo/t86_avaliar.py` | σ × EMA ablation and paper model × v2 × v2.1 on validation |

Code comments and identifiers are in Portuguese.

## ▶️ How to run

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
python -m fogo.cache --pacote dados/fogo-ro-v1.1.0 --saida cache       # inputs as of 03:00
python -m fogo.teste_injecao --pacote dados/fogo-ro-v1.1.0             # no leakage from the future
python -m fogo.lgbm                                                    # baseline (CPU)
python -m fogo.treino fila/Br_set_viz_polar_mapa.yaml --semente 0      # the paper's model (GPU)
python -m fogo.numeros_artigo                                          # tables and numbers of the paper
python -m fogo.treino fila/Br_set_viz_polar_mapa_sig05ema.yaml --semente 0   # v2 (deployment)
```

On a GPU with 8 GB, set `FOGO_CAP_LINHAS=600` (smaller batches); the value is recorded with each run.

Protocol: model and hyperparameters chosen on validation only (2024); test (2025) and prospective (2026) evaluated
once, with the frozen model.

## 💾 Data

Active fires come from the VIIRS 375 m product (S-NPP, NOAA-20 and NOAA-21) and land use from MapBiomas (Brazil,
Collection 11; Bolivia and Amazonia at the borders). The daily panel of fire units used for training (**FOGO-RO
v1.1.0**) was built from SEDAM-RO's PROTEGE system and is **not distributed in this repository**. The code expects
the package at `dados/fogo-ro-v1.1.0/`.

## 🙏 Acknowledgements

To INPE's Programa Queimadas, which, through BDQueimadas, provides the active fires, the fire-risk index and the
dry-day counts; to **SEDAM-RO** and **PROTEGE**, Rondônia's wildfire monitoring system, where this work will be
deployed.

## 📚 How to cite

```bibtex
@misc{goncalves2026direcao,
  author = {Gon{\c{c}}alves, J{\'a}der L. de Souza and Silva, Diego Furtado},
  title  = {Para onde avança a queima? Previsão da direção de expansão de focos {VIIRS} em {Rondônia}
            com uma rede por setores e uso do solo em grade polar},
  note   = {Final project, SCC5977, ICMC-USP},
  year   = {2026}
}
```
