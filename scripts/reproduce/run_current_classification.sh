#!/usr/bin/env bash
set -euo pipefail

export DATASETS="${DATASETS:-320-DIFF 320-HPV 320-PRV 320-WEAV 320-LOW 321-DIFF 321-WEAV 787-CAC 777-PRSOV}"
export RUN_TAG="${RUN_TAG:-qar_current_classification_$(date +%Y%m%d_%H%M%S)}"
models="${MODELS:-GatedTemporalCNN VSFormer LITE TimesNet PatchTST DLinear iTransformer MultiROCKET MiniROCKET}"
deep=()
rocket=()
for model in ${models}; do
  case "${model}" in
    MiniROCKET|MultiROCKET) rocket+=("${model}") ;;
    *) deep+=("${model}") ;;
  esac
done
status=0
if (( ${#deep[@]} )); then
  MODELS="${deep[*]}" bash scripts/classification/run_QAR_tsfile_shiftN80.sh || status=1
fi
if (( ${#rocket[@]} )); then
  input_args=(--max-per-class "${MAX_PER_CLASS:-0}")
  if [[ -n "${PNEUMA_SELECTION:-}" ]]; then input_args+=(--selection "${PNEUMA_SELECTION}"); fi
  for dataset in ${DATASETS}; do
    jobs=16
    if [[ "${dataset}" == 321-WEAV ]]; then jobs=8; fi
    "${ROCKET_PYTHON:-${PYTHON:-python}}" scripts/classification/run_qar_rocket_classifiers.py \
      --raw-root "${ZIP_PATH:-${RAW_ROOT:-${DATA_ROOT:-data}/pneuma}}" \
      --datasets "${dataset}" --models "${rocket[*]}" --random_state "${SEED:-2021}" \
      "${input_args[@]}" --split-boundary "${SPLIT_BOUNDARY:-${QAR_SPLIT_BOUNDARY:-rocket_float}}" \
      --n_jobs "${ROCKET_JOBS:-${jobs}}" --output_dir "${ROCKET_OUTPUT_DIR:-results/${RUN_TAG}_rocket}/${dataset}" || status=1
  done
fi
exit "${status}"
