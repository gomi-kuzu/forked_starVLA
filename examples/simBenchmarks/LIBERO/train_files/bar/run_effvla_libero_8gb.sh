#!/usr/bin/env bash
# Single-GPU EffVLA training on a VRAM-constrained machine (e.g. one RTX 3060 12GB).
# This file lives under a bar/ directory (git-ignored) so it is safe to edit freely.
set -euo pipefail

# === Edit these for your environment ===
# Use the larger of your two GPUs only (check `nvidia-smi` for the correct index).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
# Reduce CUDA allocator fragmentation -- helps when VRAM is nearly saturated.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# System nvcc (CUDA 13.3) vs. the CUDA torch was built against (12.4) differ.
# DeepSpeed's CPUAdam JIT build refuses to compile over a version mismatch by
# default even though CPUAdam doesn't actually need GPU kernels. Skip the check.
export DS_SKIP_CUDA_CHECK=1

config_yaml=./examples/simBenchmarks/LIBERO/train_files/bar/starvla_effvla_libero_8gb.yaml
run_root_dir=./playground/Checkpoints
run_id=effvla_libero_8gb_gas16
# === End of configuration ===

output_dir=${run_root_dir}/${run_id}
mkdir -p "${output_dir}"
cp "$0" "${output_dir}/"

accelerate launch \
  --config_file examples/simBenchmarks/LIBERO/train_files/bar/accelerate_zero2_offload.yaml \
  --num_processes 1 \
  starVLA/training/train_starvla.py \
  --config_yaml "${config_yaml}" \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}" \
  "$@"
  # Extra args are passed through as config overrides, e.g. to resume:
  #   bash run_effvla_libero_8gb.sh --trainer.is_resume true --trainer.stop_at_step 11000 --seed 43
  # NOTE: `is_debug: true` in the config enables a debugpy remote-debugger
  # listener (requires the `debugpy` package) -- it is NOT a "dry run / few
  # steps only" flag. Leave it false for normal training.
