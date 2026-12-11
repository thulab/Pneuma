#!/usr/bin/env bash
# Shared input flags for the three task launchers. Call from the repository root.
pneuma_input() {
  local dataset="$1" python="$2"
  if [[ -n "${COMPACT_ROOT:-}" && -z "${RAW_ROOT:-}${ZIP_PATH:-}" ]]; then
    root_path="${COMPACT_ROOT}/${dataset}"
    local saved="${root_path}/qar_compact_shiftN80.npz"
    input_args=(--root_path "${root_path}" --data_path qar_compact_shiftN80.npz)
    dimensions=$("${python}" - "${saved}" <<'PY'
import sys
import numpy as np
with np.load(sys.argv[1], allow_pickle=False) as data:
    _, length, channels = data["x"].shape
print(channels, length)
PY
)
    if [[ -n "${TARGET_CHANNEL:-}" ]]; then
      input_args+=(--pneuma_channel "${TARGET_CHANNEL}")
      dimensions="1 ${dimensions#* }"
    fi
  else
    root_path="${ZIP_PATH:-${RAW_ROOT:-${DATA_ROOT:-data}/pneuma}}"
    input_args=(--root_path "${root_path}" --pneuma_subset "${dataset}"
                --pneuma_anchor "${ANCHOR:-predict_2_3}" --pneuma_history "${HISTORY_COUNT:-0}"
                --pneuma_max_per_class "${MAX_PER_CLASS:-0}")
    if [[ -n "${PNEUMA_SELECTION:-}" ]]; then input_args+=(--pneuma_selection "${PNEUMA_SELECTION}"); fi
    if [[ -n "${TARGET_CHANNEL:-}" ]]; then input_args+=(--pneuma_channel "${TARGET_CHANNEL}"); fi
    if [[ "${NORMAL_ONLY:-1}" == 1 ]]; then input_args+=(--pneuma_normal_history); fi
    dimensions=$("${python}" - "${dataset}" "${TARGET_CHANNEL:-}" <<'PY'
import sys
from data_provider.pneuma_tsfile import feature_names, window_spec
subset, channel = sys.argv[1:]
print(1 if channel else len(feature_names(subset)), sum(pre + post for _, _, pre, post in window_spec(subset)))
PY
)
  fi
  read -r feature_count flight_length <<< "${dimensions}"
}
