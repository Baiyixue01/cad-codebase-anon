#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

python - <<'PY'
from pathlib import Path
from stage2_code_decoder import config

missing = []
for path in [config.TRAIN_MANIFEST, config.TEST_MANIFEST]:
    if not path.exists():
        missing.append(str(path))
for path in [Path(config.QWEN_MODEL_NAME), Path(config.LLAMA_MODEL_NAME)]:
    if not path.exists():
        missing.append(str(path))
if missing:
    raise SystemExit("Missing required paths:\n" + "\n".join(missing))

for exp in config.EXPERIMENTS:
    if exp["use_highlight_embedding"]:
        source = exp["embedding_source"]
        key = f"{source}_embedding_path"
        import json
        rows = []
        for manifest in [config.TRAIN_MANIFEST, config.TEST_MANIFEST]:
            rows.extend(json.loads(line) for line in manifest.read_text().splitlines() if line.strip())
        absent = [row[key] for row in rows if not Path(row[key]).exists()]
        if absent:
            raise SystemExit(f"{exp['name']} missing {len(absent)} {source} embeddings; first: {absent[0]}")

try:
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available.")
except ImportError:
    raise SystemExit("PyTorch is not installed in this environment.")
PY

CUDA_VISIBLE_DEVICES=0 python -m stage2_code_decoder.run_qwen_q1 > stage2_code_decoder/outputs/stage2_qwen25_coder_q1_no_embed/logs/stdout.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python -m stage2_code_decoder.run_qwen_q2 > stage2_code_decoder/outputs/stage2_qwen25_coder_q2_gt_embed/logs/stdout.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 python -m stage2_code_decoder.run_qwen_q3 > stage2_code_decoder/outputs/stage2_qwen25_coder_q3_pred_embed/logs/stdout.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 python -m stage2_code_decoder.run_llama_l1 > stage2_code_decoder/outputs/stage2_llama31_8b_l1_no_embed/logs/stdout.log 2>&1 &
CUDA_VISIBLE_DEVICES=4 python -m stage2_code_decoder.run_llama_l2 > stage2_code_decoder/outputs/stage2_llama31_8b_l2_gt_embed/logs/stdout.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 python -m stage2_code_decoder.run_llama_l3 > stage2_code_decoder/outputs/stage2_llama31_8b_l3_pred_embed/logs/stdout.log 2>&1 &

wait
