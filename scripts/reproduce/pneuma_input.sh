#!/usr/bin/env bash
# Shared input flags for the three task launchers. Call from the repository root.
pneuma_input() {
  local dataset="$1" python="$2" anomaly_anchor="${3:-}"
  local dimensions
  root_path="${ZIP_PATH:-${RAW_ROOT:-${DATA_ROOT:-data}/pneuma}}"
  input_args=(--root_path "${root_path}" --pneuma_subset "${dataset}"
              --pneuma_anchor "${ANCHOR:-predict_2_3}" --pneuma_history "${HISTORY_COUNT:-0}"
              --pneuma_max_per_class "${MAX_PER_CLASS:-0}")
  if [[ -n "${PNEUMA_SELECTION:-}" ]]; then input_args+=(--pneuma_selection "${PNEUMA_SELECTION}"); fi
  if [[ -n "${TARGET_CHANNEL:-}" ]]; then input_args+=(--pneuma_channel "${TARGET_CHANNEL}"); fi
  if [[ "${NORMAL_ONLY:-0}" == 1 ]]; then input_args+=(--pneuma_normal_history); fi
  if [[ -n "${anomaly_anchor}" ]]; then input_args+=(--pneuma_anomaly_anchor "${anomaly_anchor}"); fi
  dimensions=$("${python}" - "${dataset}" "${TARGET_CHANNEL:-}" "${anomaly_anchor}" <<'PY'
import sys
from data_provider.pneuma_tsfile import feature_names, window_spec
subset, channel, anchor = sys.argv[1:]
print(1 if channel else len(feature_names(subset)), sum(pre + post for _, _, pre, post in window_spec(subset, anchor or None)))
PY
)
  read -r feature_count flight_length <<< "${dimensions}"
}
