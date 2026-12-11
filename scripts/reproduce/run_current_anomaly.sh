#!/usr/bin/env bash
set -euo pipefail

DATASETS="${DATASETS:-320-DIFF 320-HPV 320-PRV 320-WEAV 320-LOW 321-DIFF 321-WEAV 787-CAC 777-PRSOV}" \
MODELS="${MODELS:-KANAD AnomalyTransformer TranAD USAD OmniAnomaly}" \
SEQ_LEN="${SEQ_LEN:-200}" TRAIN_EPOCHS="${TRAIN_EPOCHS:-10}" PATIENCE="${PATIENCE:-3}" \
ANOMALY_TRANSFORMER_BATCH_SIZE="${ANOMALY_TRANSFORMER_BATCH_SIZE:-${BATCH_SIZE:-32}}" BATCH_SIZE="${BATCH_SIZE:-128}" \
RUN_TAG="${RUN_TAG:-qar_current_anomaly_$(date +%Y%m%d_%H%M%S)}" \
bash scripts/anomaly_detection/run_QAR_anomaly_shiftN80.sh
