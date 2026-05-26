#!/usr/bin/env bash
set -euo pipefail

ENV_PATH=${ENV_PATH:-/path/to/data/envs/jepa-cad2}
PROJECT_ROOT=${PROJECT_ROOT:-/path/to/project/jepa-cad-stage2-train}
STAGE1_ROOT=${STAGE1_ROOT:-/path/to/project/jepa-cad-stage1-clip}
LOG_DIR=${LOG_DIR:-logs}
RUN_EXPORT=${RUN_EXPORT:-0}

Q1_GPU=${Q1_GPU:-0}
Q2_GPU=${Q2_GPU:-1}
Q3_GPU=${Q3_GPU:-2}

source "$ENV_PATH/bin/activate"
cd "$PROJECT_ROOT"

export PYTHONPATH="$STAGE1_ROOT:$PROJECT_ROOT:${PYTHONPATH:-}"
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

CUDA_VISIBLE_DEVICES="$Q1_GPU" nohup python -u -m stage2_code_decoder.run_qwen_q1 \
  > "$LOG_DIR/train_qwen_q1.log" 2>&1 &
pid_q1=$!

CUDA_VISIBLE_DEVICES="$Q2_GPU" nohup python -u -m stage2_code_decoder.run_qwen_q2 \
  > "$LOG_DIR/train_qwen_q2.log" 2>&1 &
pid_q2=$!

CUDA_VISIBLE_DEVICES="$Q3_GPU" nohup python -u -m stage2_code_decoder.run_qwen_q3 \
  > "$LOG_DIR/train_qwen_q3.log" 2>&1 &
pid_q3=$!

echo "started Qwen Stage2 training jobs"
echo "Q1 gpu=$Q1_GPU pid=$pid_q1 log=$LOG_DIR/train_qwen_q1.log"
echo "Q2 gpu=$Q2_GPU pid=$pid_q2 log=$LOG_DIR/train_qwen_q2.log"
echo "Q3 gpu=$Q3_GPU pid=$pid_q3 log=$LOG_DIR/train_qwen_q3.log"
