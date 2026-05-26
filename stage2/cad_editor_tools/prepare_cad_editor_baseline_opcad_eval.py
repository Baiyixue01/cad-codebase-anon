#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tempfile
import traceback
from pathlib import Path

import cadquery as cq


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--generations", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--cad-editor-data-dir", default="/path/to/project/CAD-Editor/data")
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def safe_name(text: str, fallback: str) -> str:
    value = str(text or fallback)
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return value or fallback


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_converters(data_dir: Path):
    sys.path.insert(0, str(data_dir))
    import cadeditor_sequence_to_deepcad_json as seqconv
    import json2cadquery

    return seqconv, json2cadquery


def deepcad_to_code(json2cadquery, deepcad_obj: list[dict]) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as f:
        json.dump(deepcad_obj, f, ensure_ascii=False)
        temp_path = Path(f.name)
    try:
        parsed = json2cadquery.parse_json(str(temp_path))
        return json2cadquery.generate_code(parsed, include_export=False)
    finally:
        temp_path.unlink(missing_ok=True)


def sequence_to_code(seqconv, json2cadquery, sequence: str, fallback_operation: str = "add") -> tuple[str, int]:
    pairs = seqconv.sequence_to_pairs(sequence or "", fallback_operation=fallback_operation)
    deepcad = seqconv.pairs_to_deepcad_json(pairs)
    code = deepcad_to_code(json2cadquery, deepcad)
    return code, len(pairs)


def delta_sequence_to_code(seqconv, json2cadquery, original_sequence: str, edited_sequence: str, fallback_operation: str = "add") -> tuple[str, int]:
    original_pairs = seqconv.sequence_to_pairs(original_sequence or "", fallback_operation=fallback_operation)
    edited_pairs = seqconv.sequence_to_pairs(edited_sequence or "", fallback_operation=fallback_operation)
    delta_pairs = seqconv.compute_delta_pairs(original_pairs, edited_pairs)
    deepcad = seqconv.pairs_to_deepcad_json(delta_pairs)
    code = deepcad_to_code(json2cadquery, deepcad)
    return code, len(delta_pairs)


def last_result_var(code: str) -> str:
    lhs_all = []
    for line in code.splitlines():
        m = re.match(r"\s*([A-Za-z_]\w*)\s*=", line)
        if m:
            lhs_all.append(m.group(1))
    for value in reversed(lhs_all):
        if value == "result":
            return value
    for value in reversed(lhs_all):
        if re.fullmatch(r"result_\d+", value):
            return value
    return lhs_all[-1] if lhs_all else "result"


def export_code_to_step(code: str, step_path: Path) -> tuple[bool, str]:
    step_path.parent.mkdir(parents=True, exist_ok=True)
    ns = {"cq": cq}
    try:
        exec(compile(code, "<cad_editor_baseline>", "exec"), ns, ns)
        obj = ns[last_result_var(code)]
        try:
            cq.exporters.export(obj.val(), str(step_path))
        except Exception:
            cq.exporters.export(obj, str(step_path))
        return step_path.exists(), ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def main():
    args = parse_args()
    rows = read_jsonl(Path(args.generations))
    if args.limit:
        rows = rows[: args.limit]

    out_root = Path(args.out_root)
    pre_code_dir = out_root / "pre_code"
    full_pre_code_dir = out_root / "full_pre_code"
    gt_single_step_dir = out_root / "gt_single_step"
    op_orient_dir = out_root / "op_orient_full_gt"
    prompt_csv = out_root / "prompt.csv"
    candidates_jsonl = out_root / "candidates.jsonl"
    dedup_csv = out_root / "dedup.csv"
    split_json = out_root / "split.json"
    audit_jsonl = out_root / "prepare_audit.jsonl"

    seqconv, json2cadquery = load_converters(Path(args.cad_editor_data_dir))

    prompt_rows = []
    cand_rows = []
    dedup_rows = []
    split_ids = []
    audit_rows = []

    for idx, row in enumerate(rows):
        edited_name = safe_name(row.get("edited_pic_name"), f"sample_{idx:06d}")
        group = f"{idx:06d}_{edited_name}"
        pid = f"{group}/step1"
        fname = f"{group}_step1.py"
        op = str(row.get("type") or "add").lower()

        audit = {"group_index": pid, "index": idx, "edited_pic_name": row.get("edited_pic_name")}
        try:
            original_code, n_original = sequence_to_code(seqconv, json2cadquery, row.get("original_sequence", ""), op)
            gt_full_code, n_gt_full = sequence_to_code(seqconv, json2cadquery, row.get("edited_sequence", ""), op)
            gt_delta_code, n_gt_delta = delta_sequence_to_code(
                seqconv,
                json2cadquery,
                row.get("original_sequence", ""),
                row.get("edited_sequence", ""),
                op,
            )
            pred_full_code, n_pred_full = sequence_to_code(seqconv, json2cadquery, row.get("output_infill", ""), op)

            write_text(pre_code_dir / group / fname, original_code)
            write_text(full_pre_code_dir / group / fname, original_code)
            write_text(gt_single_step_dir / group / "group_info.txt", "step1: [{1: 'CAD-Editor add'}]\n")

            gt_single_ok, gt_single_err = export_code_to_step(
                gt_delta_code,
                gt_single_step_dir / group / "step1" / "3D.step",
            )
            gt_full_ok, gt_full_err = export_code_to_step(
                gt_full_code,
                op_orient_dir / group / "1" / "next_model.step",
            )

            prompt_rows.append(
                {
                    "group_index": pid,
                    "prompt_text": row.get("instruction") or "",
                    "op": op,
                    "prev_code_path": str(pre_code_dir / group / fname),
                    "image_mask": "",
                    "embedding_path": "",
                }
            )
            cand_rows.append(
                {
                    "group_index": pid,
                    "code": pred_full_code,
                    "raw_text": row.get("output_infill") or "",
                    "backend": "CAD-Editor-official-locate-infill",
                    "err": "",
                }
            )
            dedup_rows.append({"group_index": group, "duplicate_of_group_index": ""})
            split_ids.append(pid)
            audit.update(
                {
                    "ok": True,
                    "n_original_pairs": n_original,
                    "n_gt_full_pairs": n_gt_full,
                    "n_gt_delta_pairs": n_gt_delta,
                    "n_pred_full_pairs": n_pred_full,
                    "gt_single_ok": gt_single_ok,
                    "gt_single_err": gt_single_err,
                    "gt_full_ok": gt_full_ok,
                    "gt_full_err": gt_full_err,
                }
            )
        except Exception as exc:
            audit.update({"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        audit_rows.append(audit)

    out_root.mkdir(parents=True, exist_ok=True)
    with prompt_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["group_index", "prompt_text", "op", "prev_code_path", "image_mask", "embedding_path"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(prompt_rows)
    with candidates_jsonl.open("w", encoding="utf-8") as f:
        for row in cand_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with dedup_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["group_index", "duplicate_of_group_index"])
        writer.writeheader()
        writer.writerows(dedup_rows)
    split_json.write_text(json.dumps({"test": split_ids}, ensure_ascii=False, indent=2), encoding="utf-8")
    with audit_jsonl.open("w", encoding="utf-8") as f:
        for row in audit_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({
        "rows_in": len(rows),
        "rows_prepared": len(prompt_rows),
        "prompt_csv": str(prompt_csv),
        "candidates_jsonl": str(candidates_jsonl),
        "dedup_csv": str(dedup_csv),
        "split_json": str(split_json),
        "pre_code_dir": str(pre_code_dir),
        "full_pre_code_dir": str(full_pre_code_dir),
        "gt_single_step_dir": str(gt_single_step_dir),
        "op_orient_dir": str(op_orient_dir),
        "audit_jsonl": str(audit_jsonl),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
