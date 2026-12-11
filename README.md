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

Directories `normal` and `fault_warning` contain normal and fault-warning flights, respectively. Each `.tsfile` contains one flight in the binary Apache TsFile format used by IoTDB. The data loaders open either this directory layout or its ZIP archive directly with the [Apache TsFile Python reader](https://tsfile.apache.org/UserGuide/latest/QuickStart/InterfaceDefinition/InterfaceDefinition-Python.html).

Files are named `sample_000001.tsfile`, with six-digit IDs assigned in chronological order within each subset.

## 💻 Installation

Use Python 3.10 or later on Linux or WSL. Clone the repository and install the Python dependencies:

```bash
git clone https://github.com/thulab/Pneuma.git
cd Pneuma

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The requirements install the native `tsfile==2.5.0` Python package. The benchmark reads binary TsFile data in-process and builds model windows in memory.

For CUDA, install the matching PyTorch wheel before installing `requirements.txt`.

## 🚀 Quickstart

After installation, run the following command from the repository root to try all three tasks:

```bash
bash scripts/reproduce/run_quickstart_smoke.sh
```

This reads up to 12 normal and 12 fault-warning flights from `320-DIFF` and runs one epoch per task. Set `RAW_ROOT=/path/to/Pneuma` for extracted data or `ZIP_PATH=/path/to/Pneuma.zip` for a ZIP. When `DATASETS` includes `787-CAC`, the quickstart reads up to 96 flights per class so the normal training split includes flights with complete phase windows. Set `MAX_PER_CLASS` to choose a different limit. The full experiment launchers use all eligible flights by default.

For a quick example using the included synthetic data:

```bash
python examples/qar_context60/run_tslib_smoke.py --tasks forecast classification anomaly
```

## 📈 Evaluation

Set the location of the downloaded data once. Choose either an extracted directory or its ZIP archive.

```bash
export RAW_ROOT="$PWD/data/pneuma"
# For a ZIP archive, use the following setting:
# export ZIP_PATH="/path/to/Pneuma.zip"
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
| Chronos2 | `chronos-forecasting==2.0.0` with `transformers==4.52.1` | `CHRONOS2_MODEL_PATH` |
| TiRex2 | `tirex-2` | `TIREX2_MODEL_PATH` |
| TimesFM | `timesfm==2.0.2` (2.5 model) | `TIMESFM_MODEL_PATH` |
| Toto | `toto-models` | `TOTO2_MODEL_PATH` |
| Moirai | Uni2TS with the matching model support | `MOIRAI_MODEL_PATH` |

```bash
DATASETS=320-DIFF MODELS=Chronos2 CHRONOS2_MODEL_PATH=/path/to/checkpoint \
  bash scripts/reproduce/run_current_main_forecast.sh
```

The four forecast anchors are `predict_2_3`, `predict_4_5`, `predict_5_6`, and `predict_8_9`. Full-shot models use 60 current-flight points to forecast 20. Foundation models prepend five chronological 80-point flights for a 460-point input. The released forecasting protocol standardizes each 80-point segment before the context/target split. The default foundation histories and targets use normal flights.

```bash
DATASETS=320-DIFF MODELS=Chronos2 HISTORY_COUNTS="2 3 5 8 12" \
  bash scripts/reproduce/run_current_hist_analysis.sh
DATASETS=320-DIFF MODELS=Chronos2 TARGETS="0 1" \
  bash scripts/reproduce/run_current_unimulti.sh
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

### Additional experiments

The ROCKET and aeon classifiers, reviewer baselines, and both Moirai LoRA runners accept `--raw-root /path/to/Pneuma` or `--raw-root /path/to/Pneuma.zip`. Install the model-specific dependencies for the experiment you select. The causal LoRA runner fits channel statistics on training contexts. Supply `--aligned-index-root` to reuse saved split indices.

Annotation-window tools in `tools/analysis/` write flight selection CSVs. Pass `PNEUMA_SELECTION=/path/to/W30` to the classification or anomaly launcher. For public numbered flights, provide the maintenance-event mapping to the selection tool.

For HIVE-COTE2 comparisons, pass `--contract-minutes 0` to use a fixed amount of training work. A wall-clock budget can fit a different ensemble on successive runs.

### Checking input equivalence

Run `python -m unittest discover -s tests` to test file discovery, native table and tree queries, window selection and the task protocols. To compare with previously prepared arrays for the same flights and settings, run:

```bash
python tests/compare_tsfile_reference.py \
  --raw-root /path/to/Pneuma.zip --reference-root /path/to/compact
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
