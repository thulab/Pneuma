#!/usr/bin/env bash
set -euo pipefail

DATASETS="${DATASETS:-320-DIFF 320-HPV 320-PRV 320-WEAV 320-LOW 321-DIFF 321-WEAV 787-CAC 777-PRSOV}" \
MODELS="${MODELS:-MambaSL VSFormer LITE TimesNet PatchTST DLinear iTransformer}" \
RUN_TAG="${RUN_TAG:-qar_current_classification_$(date +%Y%m%d_%H%M%S)}" \
bash scripts/classification/run_QAR_tsfile_shiftN80.sh
