# Launch the demo on native Windows, CPU only, no WSL needed:
#   powershell -ExecutionPolicy Bypass -File demo\run.ps1
# then open http://localhost:8501. First run creates demo\.venv (uv sync).
$ErrorActionPreference = "Stop"
$env:CUDA_VISIBLE_DEVICES = "-1"
Set-Location $PSScriptRoot  # so .streamlit\config.toml (theme) is picked up
uv sync --project $PSScriptRoot -q
uv run --project $PSScriptRoot streamlit run (Join-Path $PSScriptRoot "app.py")
