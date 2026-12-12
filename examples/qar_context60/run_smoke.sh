#!/usr/bin/env bash
set -euo pipefail
exec "${PYTHON:-python}" examples/qar_context60/run_evaluation_examples.py "$@"
