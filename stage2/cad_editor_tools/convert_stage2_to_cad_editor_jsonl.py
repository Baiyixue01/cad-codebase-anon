#!/usr/bin/env python3
"""Convert Stage-2 manifest rows to CAD-Editor jsonl input format.

Expected output fields per line:
- original_pic_name
- edited_pic_name
- original_sequence
- edited_sequence
- instruction
- type (optional)
- method (optional)

Usage:
    python convert_stage2_to_cad_editor_jsonl.py \
      --input /path/to/project/jepa-cad-stage2-train/stage2_code_decoder/outputs/manifests/train_stage2_manifest.jsonl \
      --output /home/byx/project/CAD-Editor/data/cad_editor_stage2_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Stage-2 manifest to CAD-Editor input format")
    parser.add_argument("--input", required=True, help="Input JSON or JSONL path")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--type", default="infill", help="Default task type if input missing")
    parser.add_argument("--method", default="copy", help="Default method if input missing")
    parser.add_argument(
        "--image-root",
        default="/path/to/data/CAD/op_orientated_render_data",
        help="Fallback image root for constructing original/edited image paths",
    )
    parser.add_argument(
        "--default-original",
        default="",
        help="Fallback path when no original image is found",
    )
    parser.add_argument(
        "--default-edited",
        default="",
        help="Fallback path when no edited image is found",
    )
    parser.add_argument(
        "--skip-empty",
        action="store_true",
        help="Skip rows with missing required fields (default keeps them but logs warnings)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Same as skip-empty; keep strict compatibility check and fail fast on first invalid row",
    )
    parser.add_argument(
        "--keep-extra",
        action="store_true",
        help="Keep extra keys from source row into output (for debugging), excluding nested payload fields",
    )
    return parser.parse_args()


def load_rows(path: str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    data = p.read_text(encoding="utf-8").strip()
    if not data:
        return []

    if p.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        return rows

    obj = json.loads(data)
    if isinstance(obj, list):
        return obj
    for key in ["data", "rows", "items", "manifest", "train", "test"]:
        if isinstance(obj, dict) and isinstance(obj.get(key), list):
            return obj[key]
    raise ValueError(f"Unsupported JSON structure: {path}")


def coalesce(row: dict[str, Any], *keys: str, default: Any = "") -> Any:
    for key in keys:
        val = row.get(key)
        if val is not None:
            if isinstance(val, str):
                s = val.strip()
                if s:
                    return s
            else:
                return val
    return default


def canonical_sample_id(row: dict[str, Any]) -> str:
    group_index = coalesce(row, "group_index")
    step_id = coalesce(row, "step_id", "step", "step_index", default="")
    if group_index and step_id != "":
        return f"{group_index}_step{str(step_id).replace('step', '').strip()}"
    sample_id = coalesce(row, "sample_id")
    return str(sample_id)


def infer_step_id(row: dict[str, Any]) -> str:
    sid = str(coalesce(row, "step_id", "step", "step_index", default="")).strip()
    if sid:
        return sid.replace("step", "")
    sample_id = coalesce(row, "sample_id")
    if isinstance(sample_id, str):
        import re

        m = re.search(r"step(\d+)", sample_id)
        if m:
            return m.group(1)
    return ""


def convert_row(row: dict[str, Any], args: argparse.Namespace) -> tuple[dict[str, Any] | None, str | None]:
    group_index = coalesce(row, "group_index", "group")
    step_id = infer_step_id(row)

    original_pic = coalesce(
        row,
        "original_pic_name",
        "before_image",
        "previous_model_image",
        "previous_model",
        default=None,
    )
    edited_pic = coalesce(
        row,
        "edited_pic_name",
        "highlight_image",
        "target_image",
        "after_image",
        default=None,
    )

    if not original_pic and group_index and step_id:
        original_pic = str(Path(args.image_root) / str(group_index) / f"step{step_id}" / "previous_model_grid.png")
    if not edited_pic and group_index and step_id:
        edited_pic = str(Path(args.image_root) / str(group_index) / f"step{step_id}" / "location.png")

    if args.default_original:
        original_pic = original_pic or args.default_original
    if args.default_edited:
        edited_pic = edited_pic or args.default_edited

    original_sequence = coalesce(
        row,
        "original_sequence",
        "history",
        "previous_code",
        "past_code",
        default="",
    )
    edited_sequence = coalesce(
        row,
        "edited_sequence",
        "target_code",
        "gt_code",
        "code",
        default="",
    )

    instruction = coalesce(
        row,
        "instruction",
        "prompt",
        "task",
        "text",
        default="",
    )

    required = {
        "original_pic_name": original_pic,
        "edited_pic_name": edited_pic,
        "original_sequence": original_sequence,
        "edited_sequence": edited_sequence,
        "instruction": instruction,
    }

    missing = [k for k, v in required.items() if not str(v).strip()]
    if missing:
        return None, f"missing required fields: {','.join(missing)}"

    item = {
        "original_pic_name": str(original_pic),
        "edited_pic_name": str(edited_pic),
        "original_sequence": str(original_sequence),
        "edited_sequence": str(edited_sequence),
        "instruction": str(instruction),
        "type": coalesce(row, "type", "task_type", default=args.type),
        "method": coalesce(row, "method", "strategy", default=args.method),
    }

    sample_id = canonical_sample_id(row)
    if sample_id:
        item["sample_id"] = sample_id
    if group_index:
        item["group_index"] = str(group_index)
    if step_id:
        item["step_id"] = str(step_id)

    if args.keep_extra:
        for k, v in row.items():
            if k not in item:
                item[k] = v

    return item, None


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = len(rows)
    written = 0
    skipped = 0
    with out_path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(rows, 1):
            if not isinstance(row, dict):
                reason = f"line {idx}: expected dict, got {type(row).__name__}"
                print(f"[warn] {reason}", file=sys.stderr)
                skipped += 1
                if args.strict:
                    raise TypeError(reason)
                continue

            out_row, reason = convert_row(row, args)
            if out_row is None:
                skipped += 1
                print(f"[warn] line {idx}: {reason}", file=sys.stderr)
                if args.strict or args.skip_empty:
                    continue
                continue

            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            written += 1

    print(f"Converted {written}/{total} rows -> {args.output}, skipped {skipped}")
    if written == 0:
        raise RuntimeError("No rows converted. Check field names or source format.")


if __name__ == "__main__":
    main()
