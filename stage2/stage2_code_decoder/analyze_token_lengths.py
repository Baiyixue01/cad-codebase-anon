import argparse
from collections import Counter

from transformers import AutoTokenizer

from . import config
from .utils import build_prompt, read_jsonl


def _percentile(values: list[int], q: float) -> int:
    values = sorted(values)
    if not values:
        return 0
    return values[int((len(values) - 1) * q)]


def _summarize(name: str, values: list[int]) -> None:
    print(
        name,
        "min", min(values) if values else 0,
        "max", max(values) if values else 0,
        "p50", _percentile(values, 0.50),
        "p90", _percentile(values, 0.90),
        "p95", _percentile(values, 0.95),
        "p99", _percentile(values, 0.99),
    )


def _load_rows(split: str) -> list[dict]:
    if split == "train":
        return read_jsonl(config.TRAIN_MANIFEST)
    if split == "test":
        return read_jsonl(config.TEST_MANIFEST)
    if split == "all":
        return read_jsonl(config.TRAIN_MANIFEST) + read_jsonl(config.TEST_MANIFEST)
    raise ValueError(f"unknown split: {split}")


def _model_paths(model: str) -> list[tuple[str, str]]:
    if model == "qwen":
        return [("qwen", config.QWEN_MODEL_NAME)]
    if model == "llama":
        return [("llama", config.LLAMA_MODEL_NAME)]
    if model == "both":
        return [("qwen", config.QWEN_MODEL_NAME), ("llama", config.LLAMA_MODEL_NAME)]
    raise ValueError(f"unknown model: {model}")


def analyze(model: str, split: str, use_highlight_embedding: bool, limits: list[int]) -> None:
    rows = _load_rows(split)
    print(f"rows: {len(rows)} split={split} use_highlight_embedding={use_highlight_embedding}")
    print(f"config.MAX_LENGTH={config.MAX_LENGTH} NUM_SOFT_TOKENS={config.NUM_SOFT_TOKENS}")

    for model_label, model_name in _model_paths(model):
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        eos = tokenizer.eos_token or ""
        prompt_lens = []
        target_lens = []
        total_lens = []
        by_step = Counter()

        for row in rows:
            prompt = build_prompt(row, use_highlight_embedding=use_highlight_embedding)
            target = row["target_code"].rstrip() + eos
            prompt_len = len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
            target_len = len(tokenizer(target, add_special_tokens=False)["input_ids"])
            total_len = prompt_len + target_len
            prompt_lens.append(prompt_len)
            target_lens.append(target_len)
            total_lens.append(total_len)
            if total_len > config.MAX_LENGTH:
                by_step[int(row["step_id"])] += 1

        print(f"\nMODEL {model_label}: {model_name}")
        _summarize("prompt", prompt_lens)
        _summarize("target", target_lens)
        _summarize("total_text", total_lens)

        for limit in limits:
            over = sum(length > limit for length in total_lens)
            print(f"over {limit}: {over}/{len(total_lens)} = {over / len(total_lens):.2%}")

        embed_text_limit = config.MAX_LENGTH - config.NUM_SOFT_TOKENS
        over_embed_limit = sum(length > embed_text_limit for length in total_lens)
        print(
            f"over MAX_LENGTH-NUM_SOFT_TOKENS ({embed_text_limit}): "
            f"{over_embed_limit}/{len(total_lens)} = {over_embed_limit / len(total_lens):.2%}"
        )

        if by_step:
            print("over MAX_LENGTH by step_id:", by_step.most_common(20))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Stage 2 prompt/target token lengths.")
    parser.add_argument("--model", choices=["qwen", "llama", "both"], default="both")
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument(
        "--use-highlight-embedding",
        action="store_true",
        help="Use the embedding-aware prompt text when counting tokens.",
    )
    parser.add_argument(
        "--limits",
        type=int,
        nargs="*",
        default=[2048, 3072, 4080, 4096, 8192],
        help="Token limits to report overflow counts for.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    analyze(
        model=args.model,
        split=args.split,
        use_highlight_embedding=args.use_highlight_embedding,
        limits=args.limits,
    )
