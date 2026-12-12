#!/usr/bin/env bash
set -euo pipefail

datasets="${DATASETS:-320-DIFF 320-HPV 320-PRV 320-WEAV 320-LOW 321-DIFF 321-WEAV 787-CAC 777-PRSOV}"
export RUN_TAG="${RUN_TAG:-qar_current_anomaly_$(date +%Y%m%d_%H%M%S)}"
transformer_batch="${ANOMALY_TRANSFORMER_BATCH_SIZE:-${BATCH_SIZE:-32}}"
status=0
for dataset in ${datasets}; do
  if [[ "${dataset}" == 321-WEAV ]]; then
    anchor=predict_2_3
    recall_rule=best_precision
    length=80
    epochs=5
    patience=2
    batch=32
  else
    anchor=''
    recall_rule=first_crossing
    length=200
    epochs=10
    patience=3
    batch=128
  fi
  DATASETS="${dataset}" ANOMALY_ANCHOR="${ANOMALY_ANCHOR-${anchor}}" \
    ANOMALY_RECALL_RULE="${ANOMALY_RECALL_RULE:-${recall_rule}}" \
    SEQ_LEN="${SEQ_LEN:-${length}}" TRAIN_EPOCHS="${TRAIN_EPOCHS:-${epochs}}" \
    PATIENCE="${PATIENCE:-${patience}}" BATCH_SIZE="${BATCH_SIZE:-${batch}}" \
    ANOMALY_TRANSFORMER_BATCH_SIZE="${transformer_batch}" \
    bash scripts/anomaly_detection/run_QAR_anomaly_shiftN80.sh || status=1
done
exit "${status}"
