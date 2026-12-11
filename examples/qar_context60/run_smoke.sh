#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${ZIP_PATH:-${RAW_ROOT:-}}" ]]; then
  python examples/qar_context60/run_evaluation_examples.py --raw-root "${ZIP_PATH:-${RAW_ROOT}}" \
    --subset "${SUBSET:-320-DIFF}" --max-per-class "${MAX_PER_CLASS:-12}" \
    --output "${OUTPUT_DIR:-examples/qar_context60/outputs/tsfile_smoke}"
  exit
fi

python examples/qar_context60/make_representative_data.py --clean --output examples/qar_context60/data
python examples/qar_context60/run_evaluation_examples.py --clean --data-root examples/qar_context60/data --output examples/qar_context60/outputs/smoke

echo "Smoke outputs: examples/qar_context60/outputs/smoke"
