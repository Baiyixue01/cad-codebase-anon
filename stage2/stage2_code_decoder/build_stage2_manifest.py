from collections import Counter
from pathlib import Path

from PIL import Image

from . import config
from .utils import (
    default_before_image,
    default_highlight_image,
    get_embedding_path,
    infer_group_index,
    infer_step_id,
    normalize_sample_id,
    read_json_or_jsonl,
    write_jsonl,
)


REQUIRED_NONEMPTY_FIELDS = ["instruction", "target_code"]
REQUIRED_PRESENT_FIELDS = ["history"]


def _operation_text(row: dict, stage1_row: dict | None = None) -> str:
    values = []
    for source in [row, stage1_row or {}]:
        for field in config.OPERATION_FIELD_CANDIDATES:
            value = source.get(field)
            if value not in [None, ""]:
                values.append(str(value))
    return " ".join(values).lower()


def _is_skipped_operation(row: dict, stage1_row: dict | None = None) -> bool:
    text = _operation_text(row, stage1_row)
    return any(keyword.lower() in text for keyword in config.SKIP_OPERATION_KEYWORDS)


def _validate_image(path: str, label: str) -> str | None:
    image_path = Path(path)
    if config.VALIDATE_IMAGE_EXISTS and not image_path.exists():
        return f"missing {label}: {path}"
    if config.VALIDATE_IMAGE_CONTENT:
        try:
            with Image.open(image_path) as image:
                image.verify()
        except Exception as exc:
            return f"bad {label}: {path} ({type(exc).__name__}: {exc})"
    return None


def _resolve_image_path(path: str | Path) -> str:
    image_path = Path(path)
    if image_path.exists():
        return str(image_path)
    try:
        rel_path = image_path.relative_to(config.DEFAULT_IMAGE_ROOT)
    except ValueError:
        return str(image_path)
    nested_path = config.IMAGE_ROOT / rel_path
    if nested_path.exists():
        return str(nested_path)
    return str(image_path)


def _load_stage1_index() -> dict[str, dict]:
    index = {}
    for manifest in [config.STAGE1_TRAIN_MANIFEST, config.STAGE1_TEST_MANIFEST]:
        for row in read_json_or_jsonl(manifest):
            group_index = infer_group_index(row)
            step_id = infer_step_id(row)
            if group_index is None or step_id is None:
                continue
            sample_id = normalize_sample_id(row.get("sample_id"), group_index, step_id)
            index[sample_id] = row
    return index


def _load_raw_rows() -> tuple[list[dict], list[dict]]:
    train_rows = read_json_or_jsonl(config.RAW_STAGE2_TRAIN)
    test_rows = read_json_or_jsonl(config.RAW_STAGE2_TEST)
    if train_rows or test_rows:
        return train_rows, test_rows

    all_rows = read_json_or_jsonl(config.RAW_STAGE2_ALL)
    train_rows = [row for row in all_rows if row.get("split") == "train"]
    test_rows = [row for row in all_rows if row.get("split") == "test"]
    return train_rows, test_rows


def _standardize_row(row: dict, split: str, stage1_index: dict[str, dict]) -> tuple[dict | None, str | None]:
    row = dict(row)
    group_index = infer_group_index(row)
    step_id = infer_step_id(row)
    if group_index is None or step_id is None:
        return None, "missing group_index or step_id"
    if step_id == 0 and ("history" not in row or row.get("history") is None):
        row["history"] = ""
    missing_present = [
        field for field in REQUIRED_PRESENT_FIELDS
        if field not in row or row.get(field) is None
    ]
    if missing_present:
        return None, f"missing required fields: {','.join(missing_present)}"

    missing = [field for field in REQUIRED_NONEMPTY_FIELDS if row.get(field) in [None, ""]]
    if missing:
        return None, f"missing required fields: {','.join(missing)}"

    sample_id = normalize_sample_id(row.get("sample_id"), group_index, step_id)
    stage1_row = stage1_index.get(sample_id, {})
    if _is_skipped_operation(row, stage1_row):
        return None, "skipped chamfer/fillet operation"

    if step_id == 0:
        previous_model_image = default_before_image(group_index, step_id)
    else:
        previous_model_image = (
            row.get("previous_model_image")
            or row.get("before_image")
            or stage1_row.get("before_image")
            or default_before_image(group_index, step_id)
        )
    highlight_image = (
        row.get("highlight_image")
        or stage1_row.get("highlight_image")
        or default_highlight_image(group_index, step_id)
    )
    previous_model_image = _resolve_image_path(previous_model_image)
    highlight_image = _resolve_image_path(highlight_image)
    for label, image_path in [
        ("previous_model_image", previous_model_image),
        ("highlight_image", highlight_image),
    ]:
        warning = _validate_image(str(image_path), label)
        if warning:
            return None, warning

    out = {
        **row,
        "sample_id": sample_id,
        "group_index": group_index,
        "step_id": step_id,
        "split": row.get("split") or split,
        "instruction": str(row["instruction"]),
        "history": str(row["history"]),
        "target_code": str(row["target_code"]),
        "previous_model_image": str(previous_model_image),
        "highlight_image": str(highlight_image),
        "gt_embedding_path": str(get_embedding_path(sample_id, "gt")),
        "pred_embedding_path": str(get_embedding_path(sample_id, "pred")),
    }
    return out, None


def build_stage2_manifest() -> None:
    config.ensure_output_dirs()
    print("loading stage1 manifests...", flush=True)
    stage1_index = _load_stage1_index()
    print(f"loaded {len(stage1_index)} stage1 rows", flush=True)
    print("loading raw stage2 rows...", flush=True)
    raw_train, raw_test = _load_raw_rows()
    print(f"loaded raw rows: train={len(raw_train)} test={len(raw_test)}", flush=True)
    warnings = []
    outputs = {}
    for split, rows in [("train", raw_train), ("test", raw_test)]:
        standardized = []
        total = len(rows)
        print(f"standardizing {split} rows: total={total}", flush=True)
        for idx, row in enumerate(rows, 1):
            out, warning = _standardize_row(row, split, stage1_index)
            if warning:
                warnings.append({"split": split, "warning": warning, "row": row})
            else:
                standardized.append(out)
            if idx == 1 or idx % 5000 == 0 or idx == total:
                print(
                    f"  {split}: {idx}/{total} kept={len(standardized)} "
                    f"warnings={len(warnings)}",
                    flush=True,
                )
        outputs[split] = standardized

    print("writing manifest files...", flush=True)
    write_jsonl(config.TRAIN_MANIFEST, outputs["train"])
    write_jsonl(config.TEST_MANIFEST, outputs["test"])
    warning_path = config.MANIFEST_DIR / "build_warnings.jsonl"
    write_jsonl(warning_path, warnings)

    counts = Counter(item["warning"] for item in warnings)
    print(f"wrote {len(outputs['train'])} train rows -> {config.TRAIN_MANIFEST}")
    print(f"wrote {len(outputs['test'])} test rows -> {config.TEST_MANIFEST}")
    print(f"warnings: {sum(counts.values())} -> {warning_path}")
    for key, value in counts.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    build_stage2_manifest()
