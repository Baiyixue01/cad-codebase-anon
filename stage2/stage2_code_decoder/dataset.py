from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from . import config
from .utils import build_prompt, read_jsonl


class Stage2ManifestDataset(Dataset):
    def __init__(self, manifest_path: Path, exp_cfg: dict):
        self.manifest_path = manifest_path
        self.exp_cfg = exp_cfg
        self.rows = read_jsonl(manifest_path)
        self.bad_rows = []
        if exp_cfg["use_highlight_embedding"]:
            source = exp_cfg["embedding_source"]
            key = f"{source}_embedding_path"
            for row in self.rows:
                if not Path(row[key]).exists():
                    self.bad_rows.append(row["sample_id"])
            if self.bad_rows:
                preview = ", ".join(self.bad_rows[:5])
                raise FileNotFoundError(
                    f"{exp_cfg['name']} requires {source} embeddings; "
                    f"missing {len(self.bad_rows)} files. First missing: {preview}"
                )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        embedding = None
        if self.exp_cfg["use_highlight_embedding"]:
            key = f"{self.exp_cfg['embedding_source']}_embedding_path"
            embedding = np.load(row[key]).astype("float32")
        return {
            "sample_id": row["sample_id"],
            "group_index": row["group_index"],
            "step_id": int(row["step_id"]),
            "instruction": row["instruction"],
            "history": row["history"],
            "target_code": row["target_code"],
            "prompt_text": build_prompt(row, self.exp_cfg["use_highlight_embedding"]),
            "highlight_embedding": embedding,
            "row": row,
        }


class Stage2TokenizedManifestDataset(Stage2ManifestDataset):
    def __init__(self, manifest_path: Path, exp_cfg: dict, tokenized_path: Path):
        super().__init__(manifest_path, exp_cfg)
        self.tokenized_path = tokenized_path
        self.offset_path = tokenized_path.with_suffix(tokenized_path.suffix + ".idx")
        if not self.tokenized_path.exists():
            raise FileNotFoundError(self.tokenized_path)
        if not self.offset_path.exists():
            raise FileNotFoundError(self.offset_path)
        self.offsets = [int(line) for line in self.offset_path.read_text(encoding="utf-8").splitlines() if line]
        if len(self.offsets) != len(self.rows):
            raise ValueError(
                f"tokenized cache row mismatch: {self.tokenized_path} has {len(self.offsets)} rows, "
                f"manifest has {len(self.rows)} rows"
            )
        self._fp = None

    def _read_tokenized_row(self, idx: int) -> dict:
        if self._fp is None:
            self._fp = self.tokenized_path.open("r", encoding="utf-8")
        self._fp.seek(self.offsets[idx])
        return json.loads(self._fp.readline())

    def __getitem__(self, idx):
        row = self.rows[idx]
        cached = self._read_tokenized_row(idx)
        if cached["sample_id"] != row["sample_id"]:
            raise ValueError(
                f"tokenized cache sample mismatch at {idx}: "
                f"{cached['sample_id']} != {row['sample_id']}"
            )
        embedding = None
        if self.exp_cfg["use_highlight_embedding"]:
            key = f"{self.exp_cfg['embedding_source']}_embedding_path"
            embedding = np.load(row[key]).astype("float32")
        return {
            "sample_id": row["sample_id"],
            "group_index": row["group_index"],
            "step_id": int(row["step_id"]),
            "input_ids": cached["input_ids"],
            "prompt_length": int(cached["prompt_length"]),
            "highlight_embedding": embedding,
            "row": row,
        }


def _truncate_prompt(tokenizer, prompt_ids: list[int], target_ids: list[int], max_length: int) -> list[int]:
    available = max_length - len(target_ids)
    if available <= 0:
        raise ValueError(
            f"target_code is longer than MAX_LENGTH ({len(target_ids)} > {max_length}); "
            "increase config.MAX_LENGTH"
        )
    if len(prompt_ids) <= available:
        return prompt_ids
    return prompt_ids[-available:]


def build_collate_fn(tokenizer, max_length: int, use_highlight_embedding: bool):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def collate(batch):
        input_ids_list = []
        labels_list = []
        attention_masks = []
        prompt_lengths = []
        max_len = 0
        for item in batch:
            prompt_ids = tokenizer(item["prompt_text"], add_special_tokens=True)["input_ids"]
            target_text = item["target_code"].rstrip() + tokenizer.eos_token
            target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]
            prompt_ids = _truncate_prompt(tokenizer, prompt_ids, target_ids, max_length)
            ids = prompt_ids + target_ids
            labels = [-100] * len(prompt_ids) + target_ids
            input_ids_list.append(ids)
            labels_list.append(labels)
            prompt_lengths.append(len(prompt_ids))
            max_len = max(max_len, len(ids))

        pad_id = tokenizer.pad_token_id
        for idx, ids in enumerate(input_ids_list):
            pad_len = max_len - len(ids)
            input_ids_list[idx] = ids + [pad_id] * pad_len
            labels_list[idx] = labels_list[idx] + [-100] * pad_len
            attention_masks.append([1] * len(ids) + [0] * pad_len)

        out = {
            "sample_ids": [item["sample_id"] for item in batch],
            "group_indices": [item["group_index"] for item in batch],
            "step_ids": [item["step_id"] for item in batch],
            "input_texts": [item["prompt_text"] for item in batch],
            "target_codes": [item["target_code"] for item in batch],
            "rows": [item["row"] for item in batch],
            "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
            "labels": torch.tensor(labels_list, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "prompt_lengths": torch.tensor(prompt_lengths, dtype=torch.long),
        }
        if use_highlight_embedding:
            out["highlight_embeddings"] = torch.tensor(
                np.stack([item["highlight_embedding"] for item in batch]),
                dtype=torch.float32,
            )
        else:
            out["highlight_embeddings"] = None
        return out

    return collate


def build_tokenized_collate_fn(pad_token_id: int, use_highlight_embedding: bool):
    def collate(batch):
        input_ids_list = []
        labels_list = []
        attention_masks = []
        prompt_lengths = []
        max_len = max(len(item["input_ids"]) for item in batch)
        for item in batch:
            ids = item["input_ids"]
            prompt_length = int(item["prompt_length"])
            labels = [-100] * prompt_length + ids[prompt_length:]
            pad_len = max_len - len(ids)
            input_ids_list.append(ids + [pad_token_id] * pad_len)
            labels_list.append(labels + [-100] * pad_len)
            attention_masks.append([1] * len(ids) + [0] * pad_len)
            prompt_lengths.append(prompt_length)

        out = {
            "sample_ids": [item["sample_id"] for item in batch],
            "group_indices": [item["group_index"] for item in batch],
            "step_ids": [item["step_id"] for item in batch],
            "input_texts": [None for _ in batch],
            "target_codes": [None for _ in batch],
            "rows": [item["row"] for item in batch],
            "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
            "labels": torch.tensor(labels_list, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "prompt_lengths": torch.tensor(prompt_lengths, dtype=torch.long),
        }
        if use_highlight_embedding:
            out["highlight_embeddings"] = torch.tensor(
                np.stack([item["highlight_embedding"] for item in batch]),
                dtype=torch.float32,
            )
        else:
            out["highlight_embeddings"] = None
        return out

    return collate
