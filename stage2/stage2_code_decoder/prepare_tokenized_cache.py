import argparse
import json
from pathlib import Path

from tqdm.auto import tqdm
from transformers import AutoTokenizer

from . import config
from .dataset import _truncate_prompt
from .utils import build_prompt, read_jsonl


def _manifest_path(split: str) -> Path:
    if split == "train":
        return config.TRAIN_MANIFEST
    if split == "test":
        return config.TEST_MANIFEST
    raise ValueError(f"unsupported split: {split}")


def prepare_tokenized_cache(exp_cfg: dict, split: str, force: bool = False) -> None:
    config.ensure_output_dirs()
    manifest_path = _manifest_path(split)
    cache_path = config.tokenized_cache_path(exp_cfg["name"], split)
    offset_path = cache_path.with_suffix(cache_path.suffix + ".idx")
    meta_path = cache_path.with_suffix(cache_path.suffix + ".meta.json")
    if cache_path.exists() and offset_path.exists() and not force:
        print(f"exists, skip: {cache_path}")
        return

    rows = read_jsonl(manifest_path)
    tokenizer = AutoTokenizer.from_pretrained(exp_cfg["base_model_name"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tmp_cache = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp_offsets = offset_path.with_suffix(offset_path.suffix + ".tmp")
    num_truncated = 0
    max_tokens = 0
    with tmp_cache.open("w", encoding="utf-8") as out, tmp_offsets.open("w", encoding="utf-8") as offsets:
        for row in tqdm(rows, desc=f"tokenize {exp_cfg['name']} {split}"):
            offsets.write(f"{out.tell()}\n")
            prompt = build_prompt(row, exp_cfg["use_highlight_embedding"])
            prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
            target_text = row["target_code"].rstrip() + tokenizer.eos_token
            target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]
            old_prompt_len = len(prompt_ids)
            prompt_ids = _truncate_prompt(tokenizer, prompt_ids, target_ids, config.MAX_LENGTH)
            if len(prompt_ids) < old_prompt_len:
                num_truncated += 1
            input_ids = prompt_ids + target_ids
            max_tokens = max(max_tokens, len(input_ids))
            out.write(
                json.dumps(
                    {
                        "sample_id": row["sample_id"],
                        "input_ids": input_ids,
                        "prompt_length": len(prompt_ids),
                        "token_length": len(input_ids),
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )

    tmp_cache.replace(cache_path)
    tmp_offsets.replace(offset_path)
    meta_path.write_text(
        json.dumps(
            {
                "experiment": exp_cfg["name"],
                "split": split,
                "manifest": str(manifest_path),
                "base_model_name": exp_cfg["base_model_name"],
                "max_length": config.MAX_LENGTH,
                "num_rows": len(rows),
                "num_truncated": num_truncated,
                "max_tokens": max_tokens,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"wrote {len(rows)} rows -> {cache_path}; "
        f"truncated={num_truncated} max_tokens={max_tokens}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-tokenize Stage 2 manifest rows for faster training.")
    parser.add_argument(
        "--experiment",
        choices=sorted(config.EXPERIMENTS_BY_NAME),
        default=config.STAGE2_QWEN_Q2["name"],
    )
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_tokenized_cache(config.EXPERIMENTS_BY_NAME[args.experiment], args.split, args.force)
