#!/usr/bin/env bash
set -euo pipefail

# Read a small real TsFile sample and run one epoch for each task.

PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-data}"
RAW_ROOT="${RAW_ROOT:-${DATA_ROOT}/pneuma}"
DATASETS="${DATASETS:-320-DIFF}"
RUN_PREFIX="${RUN_PREFIX:-quickstart_smoke_$(date +%Y%m%d_%H%M%S)}"

# The earliest normal 787-CAC flights have incomplete classification windows.
# Include enough chronological records for the one-class training split.
case " ${DATASETS} " in
  *" 787-CAC "*) export MAX_PER_CLASS="${MAX_PER_CLASS:-96}" ;;
  *)             export MAX_PER_CLASS="${MAX_PER_CLASS:-12}" ;;
esac
export RAW_ROOT

echo "[1/3] Forecast smoke"
PYTHON="${PYTHON}" \
DATA_ROOT="${DATA_ROOT}" \
DATASETS="${DATASETS}" \
MODELS="DLinear" \
RUN_TAG="${RUN_PREFIX}_forecast" \
SEQ_LEN=60 LABEL_LEN=20 PRED_LEN=20 \
TRAIN_EPOCHS=1 PATIENCE=1 BATCH_SIZE=16 NUM_WORKERS=0 \
USE_MULTI_GPU=0 CUDA_DEVICES="${CUDA_DEVICES:-0}" \
CHECKPOINTS="./checkpoints/${RUN_PREFIX}/forecast" \
LOG_DIR="./logs/${RUN_PREFIX}/forecast" \
bash scripts/long_term_forecast/run_QAR_tsfile_forecast_shiftN80.sh

echo "[2/3] Classification smoke"
PYTHON="${PYTHON}" \
DATA_ROOT="${DATA_ROOT}" \
DATASETS="${DATASETS}" \
MODELS="DLinear" \
RUN_TAG="${RUN_PREFIX}_classification" \
TRAIN_EPOCHS=1 PATIENCE=1 BATCH_SIZE=16 \
USE_MULTI_GPU=0 CUDA_DEVICES="${CUDA_DEVICES:-0}" \
CHECKPOINTS="./checkpoints/${RUN_PREFIX}/classification" \
LOG_DIR="./logs/${RUN_PREFIX}/classification" \
bash scripts/reproduce/run_current_classification.sh

echo "[3/3] Anomaly-detection smoke"
PYTHON="${PYTHON}" \
PYTHON_BIN="${PYTHON}" \
DATA_ROOT="${DATA_ROOT}" \
DATASETS="${DATASETS}" \
MODELS="AnomalyTransformer" \
RUN_TAG="${RUN_PREFIX}_anomaly" \
SEQ_LEN=80 TRAIN_EPOCHS=1 PATIENCE=1 BATCH_SIZE=16 NUM_WORKERS=0 \
CUDA_DEVICE="${CUDA_DEVICES:-0}" LOCAL_GPU=0 \
CHECKPOINTS="./checkpoints/${RUN_PREFIX}/anomaly" \
SUMMARY_DIR="./logs/${RUN_PREFIX}/anomaly" \
bash scripts/reproduce/run_current_anomaly.sh

echo "[done] summaries are under logs/${RUN_PREFIX}/"
