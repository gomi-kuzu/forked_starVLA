#!/usr/bin/env bash
# LIBERO-plus zero-shot evaluation of one checkpoint (policy server + LIBERO-plus client in one go).
#
#   bash examples/simBenchmarks/LIBERO-plus/eval_files/run_local_eval.sh CKPT OUT_DIR [STRIDE] [SUITE]
#
#   CKPT    .../<run>/checkpoints/steps_N_pytorch_model.pt (run dir needs config.yaml, dataset_statistics.json)
#   OUT_DIR where logs, <suite>.json (per category) and <suite>_episodes.jsonl go
#   STRIDE  evaluate every STRIDE-th task (default 1 = all, libero_goal has 2,591). One trial per task.
#   SUITE   default libero_goal
#
# Env: GPU_ID (default 1), PORT (default 6695), SAVE_VIDEO (default false), CONDA_SH,
#      CLEAN_INSTRUCTION (default false; true = drop perturbation ids from non-language prompts),
#      LIBERO_PLUS_HOME (default ../LIBERO-plus), CLIENT_ENV (default liberoplus).
set -eo pipefail  # no -u: conda activate scripts reference unset variables

CKPT=$(realpath "$1")
OUT_DIR=$(realpath -m "$2")
STRIDE=${3:-1}
SUITE=${4:-libero_goal}
GPU_ID=${GPU_ID:-1}
PORT=${PORT:-6695}
SAVE_VIDEO=${SAVE_VIDEO:-false}
CLEAN_INSTRUCTION=${CLEAN_INSTRUCTION:-false}
CLIENT_ENV=${CLIENT_ENV:-liberoplus}
CONDA_SH=${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}
STARVLA_DIR=$(cd "$(dirname "$0")/../../../.." && pwd)
LIBERO_PLUS_HOME=${LIBERO_PLUS_HOME:-$(dirname "$STARVLA_DIR")/LIBERO-plus}

mkdir -p "$OUT_DIR"
SERVER_LOG="$OUT_DIR/server.log"
EVAL_LOG="$OUT_DIR/eval.log"
source "$CONDA_SH"

conda activate starVLA
cd "$STARVLA_DIR"
STARVLA_DIR=$STARVLA_DIR CKPT=$CKPT GPU_ID=$GPU_ID PORT=$PORT \
  setsid bash examples/simBenchmarks/LIBERO/eval_files/run_policy_server.sh > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'kill -- -$SERVER_PID 2>/dev/null || true' EXIT

echo "waiting for policy server on :$PORT (log: $SERVER_LOG)"
until (echo > /dev/tcp/127.0.0.1/$PORT) 2>/dev/null; do
  kill -0 $SERVER_PID 2>/dev/null || { echo "server died"; tail -20 "$SERVER_LOG"; exit 1; }
  sleep 5
done

conda activate "$CLIENT_ENV"
export LIBERO_HOME=$LIBERO_PLUS_HOME LIBERO_CONFIG_PATH=$LIBERO_PLUS_HOME/libero
export PYTHONPATH=$LIBERO_PLUS_HOME:$STARVLA_DIR
export MAGICK_HOME=$CONDA_PREFIX  # Wand (sensor-noise axis) loads ImageMagick from the conda env
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python examples/simBenchmarks/LIBERO-plus/eval_files/eval_libero.py \
  --args.host 127.0.0.1 --args.port "$PORT" \
  --args.task-suite-name "$SUITE" \
  --args.num-trials-per-task 1 \
  --args.task-stride "$STRIDE" \
  $([[ $SAVE_VIDEO == true ]] && echo --args.save-video || echo --args.no-save-video) \
  $([[ $CLEAN_INSTRUCTION == true ]] && echo --args.clean-instruction || echo --args.no-clean-instruction) \
  --args.pretrained-path "$CKPT" \
  --args.video-out-path "$OUT_DIR/videos" \
  --args.log-path "$OUT_DIR" 2>&1 | tee "$EVAL_LOG"

python - "$OUT_DIR/$SUITE.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
tot = sum(v["total_count"] for v in d.values()); suc = sum(v["success_count"] for v in d.values())
for k, v in sorted(d.items()):
    print(f"{k:24s} {v['success_count']:4d}/{v['total_count']:4d} = {100*v['success_count']/max(v['total_count'],1):5.1f}%")
print(f"{'Total':24s} {suc:4d}/{tot:4d} = {100*suc/max(tot,1):5.1f}%")
EOF
