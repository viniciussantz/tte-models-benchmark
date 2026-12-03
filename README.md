# Experimentos TTE — Robustez e Data Augmentation

Benchmark comparativo de modelos de **Travel Time Estimation (TTE)** em trajetórias urbanas, contrastando arquiteturas baseadas em **GPS bruto** (`DeepTTE`, `MetaTTE`) e em **malha viária** (`MulT-TTE`, `ProbETA`) sob o mesmo conjunto de viagens e splits cronológicos.

## Estrutura do Repositório

* `models/`: implementações dos 4 modelos (`DeepTTE`, `MetaTTE`, `MulT-TTE`, `ProbETA`).
* `scripts/`:
  * `scripts/pipeline/`: preparação, exportação (`DeepTTE`, `MetaTTE`, `MulT-TTE`, `ProbETA`) e verificação `4 × 4`.
  * `scripts/porto_fmm/`: container Docker e runner do **FMM** (`Fast Map Matching`, usado no `MulT-TTE`).
  * `scripts/barefoot/`: container Docker e CLI Java offline do **Barefoot HMM** (usado no `ProbETA`).
* `datasets/` *(ignorado no Git)*:
  * `datasets/unprocessed_data/`: dados brutos originais (`Porto`, `Chengdu-UniTE`, `Harbin-DeepGTT`, `Xian-JGRM`).
  * `datasets/ready/`: dados convertidos por cidade/modelo com paridade estrita (`canonical/` + saídas intermediárias `_fmm_work/` e `_barefoot_work/`).
