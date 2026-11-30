<h1 align="center">🔥 PolarSet-C8</h1>

<p align="center"><b><i>Para onde avança a queima?</i></b></p>

<p align="center">
  Previsão da direção de expansão de focos VIIRS em Rondônia<br>com uma rede por setores e uso do solo em grade polar
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="LightGBM" src="https://img.shields.io/badge/LightGBM-4.7-2C9F45">
  <img alt="Dados" src="https://img.shields.io/badge/focos-VIIRS%20375%20m-F47230">
  <img alt="Uso do solo" src="https://img.shields.io/badge/uso%20do%20solo-MapBiomas-2E7D4F">
  <img alt="Licença" src="https://img.shields.io/badge/licen%C3%A7a-MIT-223550">
</p>

<p align="center">
  Trabalho final de <b>SCC5977 · Aprendizado de Máquina para Séries Temporais</b> (ICMC-USP, 2026)<br>
  Jáder L. de Souza Gonçalves (ICMC-USP e SEDAM-RO) · orientação: Prof. Diego Furtado Silva (ICMC-USP)<br>
  📄 <a href="artigo/para-onde-avanca-a-queima.pdf">Artigo (PDF)</a>
</p>

---

## 🎯 O problema

Às 06:00 (horário de Rondônia), para cada queima ativa, prever **para qual dos 8 setores de 45°** a frente da queima
avança nas 24 h seguintes. O alvo é circular: errar para o setor vizinho é menos grave que errar para o oposto.

<p align="center"><img src="figuras/fig1.png" width="820" alt="Uma unidade de focos, a frente, os focos novos, o deslocamento e os oito setores; à direita, os horários de cada exemplo"></p>

- **Foco:** um ponto detectado pelo sensor VIIRS (375 m), com um círculo de 400 m que acomoda a incerteza de posição.
- **Unidade:** focos cujos círculos se tocam; um foco isolado só abre uma unidade quando outro foco o toca.
- **Frente:** focos da unidade nas 24 h até as 03:00, com centroide $C$; **focos novos:** os das 24 h seguintes.
- **Alvo:** o setor que contém o deslocamento de $C$ até o centroide dos focos novos.

## 🧠 O modelo: PolarSet-C8

O nome junta as três peças do modelo:

| parte do nome | o que significa |
|---|---|
| **Polar** | o uso do solo lido numa **grade polar** em torno da queima (16 direções × 8 anéis) |
| **Set** | a nuvem de focos tratada como um **conjunto**, com autoatenção (como no Set Transformer) |
| **C8** | os **8 setores** de 45°, avaliados com os mesmos pesos, na ideia do grupo cíclico C8 das redes equivariantes a grupos |

> O "C8" indica a inspiração: os oito nós de setor partilham pesos e a cabeça é uma convolução circular. A rede como
> um todo não é equivariante a rotações, porque o ramo dos focos usa coordenadas absolutas; no artigo ela é
> descrita como **rede por setores**.


Em vez de perguntar "para onde a queima vai?", a rede faz oito perguntas, uma por setor, com os **mesmos pesos**:
cada nó olha a queima como se o seu setor fosse o norte (o **referencial do setor**). Três ramos alimentam os nós:

<p align="center"><img src="figuras/fig2.png" width="820" alt="Arquitetura: nuvem de focos, vizinhança, grade polar e atributos alimentam oito nós de setor ligados por uma convolução circular"></p>

| ramo | o que lê |
|---|---|
| **nuvem de focos** | até 128 focos, tratados como conjunto (autoatenção, como no Set Transformer), resumidos por setor |
| **vizinhança** | contagem e potência dos focos por setor e por dia nos 14 dias anteriores: a série temporal de cada direção (2 × 8 × 14) |
| **grade polar** | uso do solo do MapBiomas em 16 direções × 8 anéis (0,25 a 4 km), lido com borda circular (6 × 16 × 8) |

A cabeça liga os oito nós em ciclo por uma convolução circular, e o treino usa um **rótulo circular suavizado**
(errar para o vizinho custa menos) somado a uma perda multirrótulo.

<p align="center"><img src="figuras/fig3.png" width="820" alt="Construção da grade polar: grade sobre o mapa, janela 3 × 3 e tensor da unidade"></p>

## 📊 Resultados

Divisão por ano em que a linhagem começa: treino até 2023, validação 2024 (todas as escolhas), **teste 2025**
(resultado principal) e **2026 prospectivo** (não usado em nenhuma decisão). Rede: média de 5 sementes.

| | acerto do setor | ±1 setor | NLL ↓ | erro angular ↓ |
|---|---|---|---|---|
| **Teste 2025 · rede por setores** | **25,9 %** | **58,4 %** | **1,903** | **68,3°** |
| Teste 2025 · LightGBM | 18,5 % | 48,0 % | 2,016 | 79,6° |
| Teste 2025 · climatologia | 15,1 % | 41,0 % | 2,075 | 86,0° |
| **2026 · rede por setores** | **31,0 %** | **59,6 %** | **1,870** | **65,0°** |
| 2026 · LightGBM | 20,2 % | 46,5 % | 2,017 | 81,7° |
| acaso | 12,5 % | 37,5 % | 2,079 | 90° |

- Diferença para o LightGBM: **+7,4 p.p. [+4,7; +10,1]** em 2025 e **+10,8 p.p. [+8,1; +13,5]** em 2026 (IC 95 % por *bootstrap* de linhagens).
- Ablações (validação 2024, 5 sementes por braço): o **referencial do setor** acrescenta +1,2 p.p. [+0,4; +1,9]; a **grade polar** acrescenta +0,9 p.p. [+0,1; +1,7] e reduz a NLL em 0,019.

<p align="center"><img src="figuras/fig4.png" width="820" alt="Três exemplos reais: grade polar do uso do solo, focos de entrada, probabilidade prevista por setor e setor verdadeiro"></p>

<p align="center"><img src="figuras/fig5.png" width="760" alt="Acerto por faixa de deslocamento e acerto por quartil de confiança da previsão"></p>

O acerto cresce com o deslocamento real e com a confiança da previsão: nas queimas mais confiantes, a rede acerta
bem mais, o que serve para ordenar as queimas do dia.

## 🗂️ Estrutura

| arquivo | o que faz |
|---|---|
| `fogo/cache.py` | entradas no instante da decisão (as-of 03:00): nuvem de focos, passagens, vizinhança 2 × 8 × 14 |
| `fogo/mapa_polar.py` | grade polar do uso do solo (16 direções × 8 anéis, janela 3 × 3) |
| `fogo/teste_injecao.py` | teste de vazamento: um foco depois das 03:00 não pode mudar nenhuma entrada |
| `fogo/dados.py` | leitura do conjunto de dados e do cache |
| `fogo/modelo.py` | a rede por setores (ramos, nós de setor, cabeça circular) |
| `fogo/treino.py`, `fogo/fila.py` | treino a partir de um YAML de `fila/` e fila de experimentos |
| `fogo/lgbm.py` | LightGBM de referência |
| `fogo/metricas.py`, `fogo/numeros_artigo.py` | métricas, *bootstrap* por linhagem e os números do artigo |
| `fogo/fig4_tikz.py` | Figura 4 gerada a partir das previsões |
| `fila/Br_set_viz_polar_mapa.yaml` | o modelo do artigo; `Br_set_viz_polar.yaml` (sem a grade), `B_pt.yaml` e `Br_pt.yaml` (ablação do referencial) |

## ▶️ Como rodar

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
python -m fogo.cache --pacote dados/fogo-ro-v1.1.0 --saida cache       # entradas as-of
python -m fogo.teste_injecao --pacote dados/fogo-ro-v1.1.0             # sem vazamento do futuro
python -m fogo.lgbm                                                    # referência (CPU)
python -m fogo.treino fila/Br_set_viz_polar_mapa.yaml --semente 0      # o modelo do artigo (GPU)
python -m fogo.numeros_artigo                                          # tabelas e números do artigo
```

Protocolo: modelo e hiperparâmetros escolhidos só na validação (2024); teste (2025) e prospectivo (2026) avaliados
uma vez, com o modelo congelado.

## 💾 Dados

Os focos vêm do produto VIIRS 375 m (S-NPP, NOAA-20 e NOAA-21) e o uso do solo do MapBiomas (Brasil, Coleção 11;
Bolívia e Amazônia nas bordas). O painel diário de unidades usado no treino (**FOGO-RO v1.1.0**) foi montado a partir
do sistema PROTEGE da SEDAM-RO e **não é distribuído neste repositório**. O código espera o pacote em
`dados/fogo-ro-v1.1.0/`.

## 🙏 Agradecimentos

Ao Programa Queimadas do **INPE**, que, pelo BDQueimadas, disponibiliza os focos de queima, o risco de fogo e os dias
sem chuva; à **SEDAM-RO** e ao **PROTEGE**, sistema de monitoramento de queimadas de Rondônia, onde este trabalho vai
ser implantado.

## 📚 Como citar

```bibtex
@misc{goncalves2026direcao,
  author = {Gon{\c{c}}alves, J{\'a}der L. de Souza and Silva, Diego Furtado},
  title  = {Para onde avança a queima? Previsão da direção de expansão de focos {VIIRS} em {Rondônia}
            com uma rede por setores e uso do solo em grade polar},
  note   = {Trabalho final de SCC5977, ICMC-USP},
  year   = {2026}
}
```
