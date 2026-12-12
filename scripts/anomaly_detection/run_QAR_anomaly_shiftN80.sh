#!/usr/bin/env bash
set -euo pipefail
source scripts/reproduce/pneuma_input.sh

# QAR one-class anomaly detection.
#
# Train/val use only normal samples (label 0). Test uses the chronological last
# 20% of normal samples plus the chronological last 20% of fault samples. The
# threshold is selected from normal validation reconstruction errors, so no
# fault/test labels are used for training or thresholding.

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
DATA_ROOT="${DATA_ROOT:-data}"
RUN_TAG="${RUN_TAG:-qar_anomaly_oneclass_$(date +%Y%m%d_%H%M%S)}"
PYTHON_BIN="${PYTHON_BIN:-${PYTHON:-python}}"
IS_TRAINING="${IS_TRAINING:-1}"
DATASETS="${DATASETS:-320-DIFF 320-HPV 320-PRV 320-WEAV 320-LOW 321-DIFF 321-WEAV 787-CAC 777-PRSOV}"
MODELS="${MODELS:-KANAD AnomalyTransformer TranAD USAD OmniAnomaly}"

SEQ_LEN="${SEQ_LEN:-auto}"
BATCH_SIZE="${BATCH_SIZE:-4}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-5}"
SEED="${SEED:-2026}"
ITR="${ITR:-1}"
SPLIT_BOUNDARY="${SPLIT_BOUNDARY:-legacy_float}"
PATIENCE="${PATIENCE:-2}"
LEARNING_RATE="${LEARNING_RATE:-0.0001}"
D_MODEL="${D_MODEL:-64}"
D_FF="${D_FF:-128}"
E_LAYERS="${E_LAYERS:-2}"
N_HEADS="${N_HEADS:-4}"
# Pure one-class defaults: the threshold is computed automatically from the
# normal validation scores only. No fault label is used for fitting, direction
# selection, threshold selection, or checkpoint selection.
THRESHOLD_PERCENTILE="${THRESHOLD_PERCENTILE:-95.0}"
THRESHOLD_SOURCE="${THRESHOLD_SOURCE:-val}"
SCORE_DIRECTION="${SCORE_DIRECTION:-high}"
NUM_WORKERS="${NUM_WORKERS:-0}"
CUDA_DEVICE="${CUDA_DEVICE:-${GPU:-0}}"
LOCAL_GPU="${LOCAL_GPU:-0}"
CHECKPOINTS="${CHECKPOINTS:-./checkpoints/anomaly/${RUN_TAG}}"

SUMMARY_DIR="${SUMMARY_DIR:-logs/anomaly_detection/${RUN_TAG}}"
mkdir -p "${SUMMARY_DIR}" "${CHECKPOINTS}"
SUMMARY_FILE="${SUMMARY_DIR}/summary.tsv"
if [ ! -f "${SUMMARY_FILE}" ]; then
  printf "dataset\tmodel\tstatus\tenc_in\troot_path\tlog_file\n" > "${SUMMARY_FILE}"
fi

cd "${PROJECT_ROOT}" || exit 1
if ! command -v -- "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 1
fi

failures=0
for dataset in ${DATASETS}; do
  pneuma_input "${dataset}" "${PYTHON_BIN}" "${ANOMALY_ANCHOR:-}"
  enc_in="${feature_count}"
  seq_len="${SEQ_LEN}"
  if [[ "${seq_len}" == "auto" ]]; then seq_len="${flight_length}"; fi

  for model in ${MODELS}; do
    batch_size="${BATCH_SIZE}"
    if [[ "${model}" == AnomalyTransformer ]]; then
      batch_size="${ANOMALY_TRANSFORMER_BATCH_SIZE:-${BATCH_SIZE}}"
    fi
    log_file="${SUMMARY_DIR}/${dataset}_${model}.log"
    echo "[run] dataset=${dataset} model=${model} enc_in=${enc_in} seq_len=${seq_len} log=${log_file}"
    set +e
    CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "${PYTHON_BIN}" -u run.py \
      --task_name anomaly_detection \
      --is_training "${IS_TRAINING}" \
      --model_id "${RUN_TAG}_${dataset}" \
      --model "${model}" \
      --data QAR_anomaly \
      "${input_args[@]}" \
      --features M \
      --seq_len "${seq_len}" \
      --pred_len 0 \
      --enc_in "${enc_in}" \
      --dec_in "${enc_in}" \
      --c_out "${enc_in}" \
      --d_model "${D_MODEL}" \
      --d_ff "${D_FF}" \
      --e_layers "${E_LAYERS}" \
      --d_layers 1 \
      --n_heads "${N_HEADS}" \
      --top_k 3 \
      --batch_size "${batch_size}" \
      --train_epochs "${TRAIN_EPOCHS}" \
      --patience "${PATIENCE}" \
      --learning_rate "${LEARNING_RATE}" \
      --seed "${SEED}" \
      --qar_split_boundary "${SPLIT_BOUNDARY}" \
      --itr "${ITR}" \
      --num_workers "${NUM_WORKERS}" \
      --gpu "${LOCAL_GPU}" \
      --checkpoints "${CHECKPOINTS}" \
      --des oneclass_val_threshold \
      --anomaly_threshold_source "${THRESHOLD_SOURCE}" \
      --anomaly_threshold_percentile "${THRESHOLD_PERCENTILE}" \
      --anomaly_score_direction "${SCORE_DIRECTION}" \
      --anomaly_level window \
      --anomaly_recall_rule "${ANOMALY_RECALL_RULE:-first_crossing}" \
      > "${log_file}" 2>&1
    status=$?
    set -e
    if (( status != 0 )); then failures=$((failures + 1)); fi
    printf "%s\t%s\t%s\t%s\t%s\t%s\n" "${dataset}" "${model}" "${status}" "${enc_in}" "${root_path}" "${log_file}" >> "${SUMMARY_FILE}"
  done
done

echo "[done] summary: ${SUMMARY_FILE}"
if (( failures > 0 )); then exit 1; fi
