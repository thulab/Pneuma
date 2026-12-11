$ErrorActionPreference = "Stop"
$pneumaPython = if ($env:PYTHON) { $env:PYTHON } else { "python" }
& $pneumaPython (Join-Path $PSScriptRoot "run_evaluation_examples.py") @args
exit $LASTEXITCODE
