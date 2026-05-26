import csv
import json
import random
import re
from pathlib import Path

import numpy as np

from . import config


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def read_json_or_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ["data", "train", "test", "samples"]:
            if isinstance(data.get(key), list):
                return data[key]
    raise ValueError(f"Unsupported json structure: {path}")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return read_json_or_jsonl(path)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_sample_id(sample_id: str | None, group_index: str, step_id: int | str) -> str:
    if sample_id:
        sample_id = str(sample_id).strip().replace("/", "_")
        sample_id = re.sub(r"_?step_?(\d+)$", r"_step\1", sample_id)
        sample_id = re.sub(r"_+", "_", sample_id)
        if "_step" in sample_id:
            return sample_id
    return f"{group_index}_step{int(step_id)}"


def infer_step_id(row: dict) -> int | None:
    for key in ["step_id", "step", "step_index"]:
        if key in row and row[key] not in [None, ""]:
            value = str(row[key]).replace("step", "")
            return int(value)
    sample_id = str(row.get("sample_id", ""))
    match = re.search(r"step_?(\d+)", sample_id)
    if match:
        return int(match.group(1))
    return None


def infer_group_index(row: dict) -> str | None:
    for key in ["group_index", "group_id", "uid"]:
        if row.get(key):
            return str(row[key])
    sample_id = str(row.get("sample_id", ""))
    match = re.match(r"(.+?)(?:/|_)step_?\d+$", sample_id)
    if match:
        return match.group(1)
    return None


def get_embedding_path(sample_id: str, source: str) -> Path:
    if source == "gt":
        return config.GT_EMBED_DIR / f"{sample_id}.npy"
    if source == "pred":
        return config.PRED_EMBED_DIR / f"{sample_id}.npy"
    raise ValueError(f"Unknown embedding source: {source}")


def default_before_image(group_index: str, step_id: int) -> str:
    if step_id <= 0:
        return str(config.EMPTY_BEFORE_IMAGE)
    return str(config.IMAGE_ROOT / group_index / f"step{step_id}" / config.BEFORE_IMAGE_NAME)


def default_highlight_image(group_index: str, step_id: int) -> str:
    return str(config.IMAGE_ROOT / group_index / f"step{step_id}" / config.HIGHLIGHT_IMAGE_NAME)


def build_prompt(row: dict, use_highlight_embedding: bool = False) -> str:
    parts = [config.SYSTEM_PROMPT]
    if use_highlight_embedding:
        parts.append(config.EMBEDDING_NOTICE)
    parts.extend(
        [
            "Previous modeling history:",
            str(row.get("history", "")).strip(),
            "Current instruction:",
            str(row.get("instruction", "")).strip(),
            "Output only the current step CadQuery code:",
        ]
    )
    return "\n\n".join(parts).strip() + "\n"


def append_csv_row(path: Path, fieldnames: list[str], row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})

