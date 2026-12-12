#!/usr/bin/env bash
set -euo pipefail

DATASETS="${DATASETS:-320-DIFF 320-HPV 320-PRV 320-WEAV 320-LOW 321-DIFF 321-WEAV 787-CAC 777-PRSOV}"
ANCHORS="${ANCHORS:-predict_2_3 predict_4_5 predict_5_6 predict_8_9}"
MODELS="${MODELS:-Chronos2 TiRex2 Toto}"
TARGETS="${TARGETS:-0}"
RUN_TAG_PREFIX="${RUN_TAG_PREFIX:-qar_context60_unimulti}"

for anchor in ${ANCHORS}; do
  echo "[multivariate direct] anchor=${anchor}"
  ANCHOR="${anchor}" HISTORY_COUNT="5" \
  DATASETS="${DATASETS}" \
  MODELS="${MODELS}" \
  RUN_TAG="${RUN_TAG_PREFIX}_multivar_hist5_${anchor}_$(date +%Y%m%d_%H%M%S)" \
  SEQ_LEN=460 LABEL_LEN=20 PRED_LEN=20 \
  bash scripts/long_term_forecast/run_QAR_tsfile_zero_shot_forecast_shiftN80.sh

  for target in ${TARGETS}; do
    echo "[univariate] anchor=${anchor} target=${target}"
    TARGET_CHANNEL="${target}" HISTORY_COUNT=5 ANCHOR="${anchor}" \
    DATASETS="${DATASETS}" \
    MODELS="${MODELS}" \
    RUN_TAG="${RUN_TAG_PREFIX}_univar_hist5_${anchor}_target${target}_$(date +%Y%m%d_%H%M%S)" \
    SEQ_LEN=460 LABEL_LEN=20 PRED_LEN=20 \
    bash scripts/long_term_forecast/run_QAR_tsfile_zero_shot_forecast_shiftN80.sh
  done
done

echo "[note] For the paper table, run all feature indices and aggregate by stitching pred.npy tensors in feature-index order."
