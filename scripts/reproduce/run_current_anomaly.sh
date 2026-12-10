#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data}"
COMPACT_ROOT="${COMPACT_ROOT:-${DATA_ROOT}/compact/classification}" \
DATASETS="${DATASETS:-320-DIFF 320-HPV 320-PRV 320-WEAV 320-LOW 321-DIFF 321-WEAV 787-CAC 777-PRSOV}" \
MODELS="${MODELS:-KANAD AnomalyTransformer TranAD USAD OmniAnomaly}" \
RUN_TAG="${RUN_TAG:-qar_current_anomaly_$(date +%Y%m%d_%H%M%S)}" \
bash scripts/anomaly_detection/run_QAR_anomaly_shiftN80.sh
