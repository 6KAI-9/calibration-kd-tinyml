#!/usr/bin/env bash
# Project environment for WSL2 (docs/DECISIONS.md, 2026-10-28). Source it; do not execute it.
#
# The venv lives on WSL ext4, outside the repo on /mnt/c (cross-filesystem I/O is slow).
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/.venvs/calibration-kd-tinyml}"
export UV_LINK_MODE=copy
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$HOME/.local/bin:$PATH"

# GPU determinism (src/determinism.py sets the same flags for `python -m src.*`). They must be in
# the environment before TensorFlow is imported.
export TF_CUDNN_DETERMINISTIC=1
case " ${XLA_FLAGS:-} " in
  *" --xla_gpu_deterministic_ops=true "*) ;;
  *) export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_deterministic_ops=true" ;;
esac

# TF 2.21.0 wheel bug: libtensorflow_framework.so.2, which dlopens the CUDA libraries, has no
# RUNPATH entry for nvidia/cusolver/lib. libcusolver.so.11 then fails to load and TF silently
# skips GPU registration. Putting the directory on the loader path restores GPU:0.
_cusolver_lib="$UV_PROJECT_ENVIRONMENT/lib/python3.12/site-packages/nvidia/cusolver/lib"
if [ -d "$_cusolver_lib" ]; then
  export LD_LIBRARY_PATH="$_cusolver_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
unset _cusolver_lib
