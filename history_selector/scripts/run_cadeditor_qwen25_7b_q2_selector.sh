#!/usr/bin/env bash
set -euo pipefail

PY=${PY:-/path/to/data/envs/trl/bin/python}
CAD_EDITOR=${CAD_EDITOR:-/path/to/project/CAD-Editor}
OPCAD_RESULT=${OPCAD_RESULT:-/path/to/data/CAD/inference_result/jepa-cad/op-cad}
OUT_DIR=${OUT_DIR:-$OPCAD_RESULT/cad-editor-qwen25-coder-7b-q2-selector-best}

BASE_MODEL=${BASE_MODEL:-/path/to/data/inference_model/Qwen2.5-Coder-7B-Instruct}
LORA=${LORA:-/path/to/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/stage2_qwen25_coder_7b_q2_gt_embed_selector_dpo_mixed_copstyle/checkpoints/best_lora}
INPUT=${INPUT:-$OPCAD_RESULT/cad-editor/opcad_cadeditor_locate_pred.jsonl}

BATCH_SIZE=${BATCH_SIZE:-4}
MAX_INPUT_TOKENS=${MAX_INPUT_TOKENS:-32768}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-512}
NPROC_GEOM=${NPROC_GEOM:-32}
NPROC_METRIC=${NPROC_METRIC:-32}

mkdir -p "$OUT_DIR" "$OUT_DIR/logs"

cd "$CAD_EDITOR"

"$PY" finetune/qwen_cadeditor_sample_batch_local.py \
  --task_type mask \
  --base_model_path "$BASE_MODEL" \
  --model_path "$LORA" \
  --data_path "$INPUT" \
  --out_path "$OUT_DIR/opcad_cadeditor_locate_pred.jsonl" \
  --batch_size "$BATCH_SIZE" \
  --max_input_tokens "$MAX_INPUT_TOKENS" \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --temperature 0.0 \
  --top_p 1.0 \
  --precision bf16 \
  --attn_impl sdpa \
  2>&1 | tee "$OUT_DIR/logs/mask.log"

"$PY" finetune/qwen_cadeditor_sample_batch_local.py \
  --task_type infill \
  --base_model_path "$BASE_MODEL" \
  --model_path "$LORA" \
  --data_path "$OUT_DIR/opcad_cadeditor_locate_pred.jsonl" \
  --out_path "$OUT_DIR/opcad_cadeditor_infill_pred.jsonl" \
  --batch_size "$BATCH_SIZE" \
  --max_input_tokens "$MAX_INPUT_TOKENS" \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --temperature 0.0 \
  --top_p 1.0 \
  --precision bf16 \
  --attn_impl sdpa \
  2>&1 | tee "$OUT_DIR/logs/infill.log"

cd /path/to/data/CAD/inference_result/jepa-cad/op-cad/cad-editor
"$PY" convert_cadeditor_predictions_to_eval_geometry.py \
  --input-jsonl "$OUT_DIR/opcad_cadeditor_infill_pred.jsonl" \
  --out-root "$OUT_DIR/eval_geometry" \
  --nproc "$NPROC_GEOM" \
  2>&1 | tee "$OUT_DIR/logs/convert_geometry.log"

cp /path/to/data/CAD/inference_result/jepa-cad/op-cad/cad-editor/eval_geometry/evaluate_paired_pointclouds.py "$OUT_DIR/eval_geometry/evaluate_paired_pointclouds.py"
"$PY" "$OUT_DIR/eval_geometry/evaluate_paired_pointclouds.py" \
  --manifest "$OUT_DIR/eval_geometry/paired_manifest.jsonl" \
  --out-dir "$OUT_DIR/eval_geometry/metrics" \
  --nproc "$NPROC_METRIC" \
  2>&1 | tee "$OUT_DIR/logs/evaluate_paired_pointclouds.log"

python - <<PY
import json
from pathlib import Path
out = Path("$OUT_DIR")
stats = {
    "input": "$INPUT",
    "output_dir": str(out),
    "base_model": "$BASE_MODEL",
    "lora": "$LORA",
    "mask_output": str(out / "opcad_cadeditor_locate_pred.jsonl"),
    "infill_output": str(out / "opcad_cadeditor_infill_pred.jsonl"),
    "geometry_summary": str(out / "eval_geometry" / "geometry_summary.json"),
    "metrics_summary": str(out / "eval_geometry" / "metrics" / "paired_metrics_summary.json"),
}
(out / "opcad_cadeditor_qwen25_7b_q2_selector_run_stats.json").write_text(
    json.dumps(stats, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(json.dumps(stats, ensure_ascii=False, indent=2))
PY
