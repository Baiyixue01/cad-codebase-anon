#!/usr/bin/env bash
set -euo pipefail

ENV_PATH=${ENV_PATH:-/path/to/data/envs/jepa-cad2}
PROJECT_ROOT=${PROJECT_ROOT:-/path/to/project/jepa-cad-stage2-train}
STAGE1_ROOT=${STAGE1_ROOT:-/path/to/project/jepa-cad-stage1-clip}
LOG_DIR=${LOG_DIR:-logs}

Q2_GPUS=${Q2_GPUS:-0,1,2,3}
Q3_GPUS=${Q3_GPUS:-4,5,6,7}
Q2_NUM_PROCESSES=${Q2_NUM_PROCESSES:-4}
Q3_NUM_PROCESSES=${Q3_NUM_PROCESSES:-4}
Q2_PORT=${Q2_PORT:-29521}
Q3_PORT=${Q3_PORT:-29522}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-4}

source "$ENV_PATH/bin/activate"
cd "$PROJECT_ROOT"

export PYTHONPATH="$STAGE1_ROOT:$PROJECT_ROOT:${PYTHONPATH:-}"
export GRADIENT_ACCUMULATION_STEPS
mkdir -p "$LOG_DIR"

python - <<'PY'
from pathlib import Path
from stage2_code_decoder import config
from stage2_code_decoder.utils import read_jsonl

required = [
    config.TRAIN_MANIFEST,
    config.TEST_MANIFEST,
    Path(config.QWEN_MODEL_NAME),
]
missing = [str(path) for path in required if not Path(path).exists()]
if missing:
    raise SystemExit("Missing required files:\n" + "\n".join(missing))

rows = read_jsonl(config.TRAIN_MANIFEST) + read_jsonl(config.TEST_MANIFEST)
for source in ["gt", "pred"]:
    key = f"{source}_embedding_path"
    absent = [row[key] for row in rows if not Path(row[key]).exists()]
    if absent:
        raise SystemExit(
            f"Missing {len(absent)} {source} embeddings; first missing: {absent[0]}\n"
            "Run precompute_embeddings before launching Q2/Q3."
        )

print(f"preflight ok: rows={len(rows)} MAX_LENGTH={config.MAX_LENGTH}")
PY

if ! command -v accelerate >/dev/null 2>&1; then
  echo "accelerate not found. Install/activate an environment with accelerate." >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="$Q2_GPUS" nohup accelerate launch \
  --multi_gpu \
  --num_processes "$Q2_NUM_PROCESSES" \
  --main_process_port "$Q2_PORT" \
  -m stage2_code_decoder.train \
  --experiment stage2_qwen25_coder_q2_gt_embed \
  --resume \
  > "$LOG_DIR/train_qwen_q2_accelerate.log" 2>&1 &
pid_q2=$!

CUDA_VISIBLE_DEVICES="$Q3_GPUS" nohup accelerate launch \
  --multi_gpu \
  --num_processes "$Q3_NUM_PROCESSES" \
  --main_process_port "$Q3_PORT" \
  -m stage2_code_decoder.train \
  --experiment stage2_qwen25_coder_q3_pred_embed \
  --resume \
  > "$LOG_DIR/train_qwen_q3_accelerate.log" 2>&1 &
pid_q3=$!

echo "started Qwen embedding Accelerate jobs"
echo "Q2 gpus=$Q2_GPUS processes=$Q2_NUM_PROCESSES pid=$pid_q2 log=$LOG_DIR/train_qwen_q2_accelerate.log"
echo "Q3 gpus=$Q3_GPUS processes=$Q3_NUM_PROCESSES pid=$pid_q3 log=$LOG_DIR/train_qwen_q3_accelerate.log"
echo "GRADIENT_ACCUMULATION_STEPS=$GRADIENT_ACCUMULATION_STEPS"
