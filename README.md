# Pneuma: A Large-Scale Real-World Time Series Benchmark for Commercial Aircraft Predictive Maintenance

<p align="center">
  <a href="https://arxiv.org/abs/2610.37563"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg?logo=arxiv" alt="Paper"></a>
  <a href="https://github.com/thulab/Pneuma"><img src="https://img.shields.io/badge/GitHub-Code-black?logo=github" alt="Code"></a>
  <a href="https://huggingface.co/datasets/IndustrialAIGroup/Pneuma"><img src="https://img.shields.io/badge/Hugging_Face-Data-F8D44E.svg?logo=huggingface" alt="Data"></a>
</p>

This is the official repository for our paper [Pneuma](https://arxiv.org/abs/2610.37563) (**KDD 2027, Datasets and Benchmarks Track**).

## 📄 Introduction

Pneuma provides nearly one billion time steps of real-world multivariate flight data for predictive maintenance in commercial aviation. Collected during routine operations of aircraft in commercial service, the data spans four aircraft types and nine fault scenarios, with warning labels derived from documented maintenance events. It reflects practical challenges in aircraft maintenance, including class imbalance, subtle fault signatures, and variation across aircraft configurations and operating conditions.

Pneuma establishes a standardized benchmark for multivariate forecasting, supervised fault classification, and unsupervised anomaly detection. Shared preprocessing, sample construction based on flight phases, chronological data splits, and consistent evaluation protocols support systematic comparison across the three tasks. Preprocessing tools, model implementations, and evaluation scripts are available in the [code repository](https://github.com/thulab/Pneuma).

![Overview of the Pneuma dataset and benchmark](assets/intro.png)

## 📊 Dataset

**Dataset page:** [Hugging Face](https://huggingface.co/datasets/IndustrialAIGroup/Pneuma).

Pneuma contains the following subsets, organized by aircraft type and fault scenario:

| Subset | Aircraft | Fault scenario |
| --- | --- | --- |
| 320-DIFF | A320 | Pressure-sensing line fault |
| 320-HPV | A320 | High-pressure valve fault |
| 320-PRV | A320 | Pressure-regulating valve fault |
| 320-WEAV | A320 | Bleed-air duct leakage |
| 320-LOW | A320 | PRV leakage with low transfer pressure |
| 321-DIFF | A321 | Pressure-sensing line fault |
| 321-WEAV | A321 | Bleed-air duct leakage |
| 787-CAC | B787 | Cabin air compressor fault |
| 777-PRSOV | B777 | Pressure-regulating and shutoff valve fault |

Download the dataset from Hugging Face to `data/pneuma/`. Each flight is stored in Apache TsFile format:

```text
data/pneuma/<subset>/<label>/<sample>.tsfile
```

Directories `normal` and `fault_warning` contain normal and fault-warning flights, respectively. The preprocessing scripts read the TsFile directories directly.

Files are named `sample_000001.tsfile`, with six-digit IDs assigned in chronological order within each subset.

## 💻 Installation

We use Python 3.10 and JDK 21 on Linux or WSL. Clone the repository and install the Python dependencies:

```bash
git clone https://github.com/thulab/Pneuma.git
cd Pneuma

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install the Apache TsFile reader and ensure that `java` and `javac` are on `PATH`:

```bash
mkdir -p data/iotdb-2.0.2-lib
curl -fL \
  https://repo.maven.apache.org/maven2/org/apache/tsfile/tsfile/2.1.0/tsfile-2.1.0-jar-with-dependencies.jar \
  -o data/iotdb-2.0.2-lib/tsfile-2.1.0-jar-with-dependencies.jar
```

For CUDA, install the matching PyTorch wheel before installing `requirements.txt`.

## 🚀 Quickstart

After installation, run the following command from the repository root to try all three tasks:

```bash
bash scripts/reproduce/run_quickstart_smoke.sh
```

This prepares a small subset of `320-DIFF` and runs forecasting, classification, and anomaly detection. Use `RAW_ROOT=/path/to/data` to select a different dataset location.

For a quick example using the included synthetic data:

```bash
python examples/qar_context60/run_tslib_smoke.py --tasks forecast classification anomaly
```

## 📈 Evaluation

To run the benchmark experiments, first prepare the data:

```bash
export DATA_ROOT="$PWD/data/full"
RAW_ROOT="$PWD/data/pneuma" \
IOTDB_LIB="$PWD/data/iotdb-2.0.2-lib" \
  bash scripts/reproduce/prepare_current_caches.sh
```

The examples below use `320-DIFF`. Set `DATASETS` and `MODELS` to select other datasets and models, or omit `DATASETS` to evaluate all nine datasets.

Logs, checkpoints, and predictions are saved in `logs/`, `checkpoints/`, and `results/`, respectively. Additional experiment launchers are available in [`scripts/reproduce/`](scripts/reproduce/).

### Forecasting

#### Full-shot models

```bash
DATASETS=320-DIFF MODELS=DLinear \
  bash scripts/reproduce/run_current_fullshot_forecast.sh
```

#### Foundation models

For foundation model evaluation, install the corresponding package and set the checkpoint path:

| Model | Package | Checkpoint variable |
| --- | --- | --- |
| Chronos2 | Chronos with `Chronos2Pipeline` | `CHRONOS2_MODEL_PATH` |
| TiRex2 | `tirex-2` | `TIREX2_MODEL_PATH` |
| TimesFM | TimesFM 2.5 | `TIMESFM_MODEL_PATH` |
| Toto | `toto-models` | `TOTO2_MODEL_PATH` |
| Moirai | Uni2TS with the matching model support | `MOIRAI_MODEL_PATH` |

```bash
DATASETS=320-DIFF MODELS=Chronos2 CHRONOS2_MODEL_PATH=/path/to/checkpoint \
  bash scripts/reproduce/run_current_main_forecast.sh
```

### Classification

```bash
DATASETS=320-DIFF MODELS=DLinear \
  bash scripts/reproduce/run_current_classification.sh
```

### Anomaly Detection

```bash
DATASETS=320-DIFF MODELS=AnomalyTransformer \
  bash scripts/reproduce/run_current_anomaly.sh
```

## ⚖️ License

The code is released under the [MIT License](LICENSE).

## 📜 Citation

If you find Pneuma useful in your research, please cite our paper:

```bibtex
@article{lin2026pneuma,
  title={Pneuma: A Large-Scale Real-World Time Series Benchmark for Commercial Aircraft Predictive Maintenance},
  author={Lin, Jiafeng and Zhang, Yutian and Zhang, Huan and Wang, Yuxuan and Feng, Jinyan and Liu, Yuhui and Pei, Zhongyi and Wang, Jianmin},
  journal={arXiv preprint arXiv:2610.37563},
  year={2026}
}
```
