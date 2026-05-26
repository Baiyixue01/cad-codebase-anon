import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

from . import config
from .utils import read_jsonl


def _load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def _pool_vision_output(outputs):
    if getattr(outputs, "pooler_output", None) is not None:
        return outputs.pooler_output
    return outputs.last_hidden_state[:, 0]


def _save_embedding(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vec = tensor.detach().float().cpu().numpy()
    if vec.ndim == 2:
        vec = vec[0]
    np.save(path, vec.astype("float32"))


def _all_manifest_rows() -> list[dict]:
    return read_jsonl(config.TRAIN_MANIFEST) + read_jsonl(config.TEST_MANIFEST)


def _shard_rows(rows: list[dict], num_shards: int, shard_id: int) -> list[dict]:
    if num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError("--shard-id must satisfy 0 <= shard_id < num_shards")
    return [row for idx, row in enumerate(rows) if idx % num_shards == shard_id]


def precompute_gt_embeddings(rows: list[dict]) -> dict:
    from transformers import AutoImageProcessor, AutoModel

    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(config.DINO_REG_GIANT_MODEL_NAME)
    model = AutoModel.from_pretrained(config.DINO_REG_GIANT_MODEL_NAME).to(device).eval()
    stats = {"total": len(rows), "generated": 0, "skipped": 0, "failed": 0}
    for row in tqdm(rows, desc="gt embeddings"):
        out_path = Path(row["gt_embedding_path"])
        if out_path.exists():
            stats["skipped"] += 1
            continue
        try:
            image = _load_image(row["highlight_image"])
            inputs = processor(images=image, return_tensors="pt", size={"height": config.IMAGE_SIZE, "width": config.IMAGE_SIZE})
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.no_grad():
                z = _pool_vision_output(model(**inputs))
                if config.NORMALIZE_EMBEDDINGS:
                    z = F.normalize(z, dim=-1)
            _save_embedding(out_path, z)
            stats["generated"] += 1
        except Exception as exc:
            stats["failed"] += 1
            print(f"failed gt {row['sample_id']}: {exc}")
    return stats


def precompute_pred_embeddings(rows: list[dict]) -> dict:
    sys.path.insert(0, str(config.STAGE1_ROOT))
    from transformers import AutoImageProcessor, AutoTokenizer
    from jepa_stage1_clip_ablation import config as stage1_config
    from jepa_stage1_clip_ablation.model import create_model

    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    exp_cfg = getattr(stage1_config, config.STAGE1_CONFIG_NAME)
    image_processor = AutoImageProcessor.from_pretrained(exp_cfg["vision_model_name"])
    tokenizer = AutoTokenizer.from_pretrained(exp_cfg["text_model_name"])
    model = create_model(exp_cfg).to(device).eval()
    checkpoint = torch.load(config.STAGE1_BEST_CHECKPOINT, map_location=device)
    state_dict = checkpoint.get("model", checkpoint.get("model_state_dict", checkpoint))
    model.load_state_dict(state_dict, strict=False)
    stats = {"total": len(rows), "generated": 0, "skipped": 0, "failed": 0}
    for row in tqdm(rows, desc="pred embeddings"):
        out_path = Path(row["pred_embedding_path"])
        if out_path.exists():
            stats["skipped"] += 1
            continue
        try:
            image = _load_image(row["previous_model_image"])
            image_inputs = image_processor(
                images=image,
                return_tensors="pt",
                size={"height": config.IMAGE_SIZE, "width": config.IMAGE_SIZE},
            )
            text_inputs = tokenizer(row["instruction"], return_tensors="pt", padding=True, truncation=True)
            image_inputs = {key: value.to(device) for key, value in image_inputs.items()}
            text_inputs = {key: value.to(device) for key, value in text_inputs.items()}
            with torch.no_grad():
                if exp_cfg["fusion_arch"] == "mlp":
                    z_context = model.fuse_mlp(
                        image_inputs["pixel_values"],
                        text_inputs["input_ids"],
                        text_inputs["attention_mask"],
                    )
                else:
                    z_context = model.fuse_transformer(
                        image_inputs["pixel_values"],
                        text_inputs["input_ids"],
                        text_inputs["attention_mask"],
                    )
                z = model.predictor(z_context)
                if config.NORMALIZE_EMBEDDINGS:
                    z = F.normalize(z, dim=-1)
            _save_embedding(out_path, z)
            stats["generated"] += 1
        except Exception as exc:
            stats["failed"] += 1
            print(f"failed pred {row['sample_id']}: {exc}")
    return stats


def precompute_embeddings(
    mode: str = "both",
    num_shards: int = 1,
    shard_id: int = 0,
) -> None:
    config.ensure_output_dirs()
    rows = _all_manifest_rows()
    shard_rows = _shard_rows(rows, num_shards, shard_id)
    print(
        f"rows: total={len(rows)} shard={shard_id}/{num_shards} "
        f"shard_rows={len(shard_rows)} mode={mode}",
        flush=True,
    )
    if mode in ["gt", "both"]:
        print("gt:", precompute_gt_embeddings(shard_rows), flush=True)
    if mode in ["pred", "both"]:
        print("pred:", precompute_pred_embeddings(shard_rows), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute Stage 2 highlight embeddings.")
    parser.add_argument(
        "--mode",
        choices=["gt", "pred", "both"],
        default="both",
        help="Which embedding set to generate.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of data shards for parallel preprocessing.",
    )
    parser.add_argument(
        "--shard-id",
        type=int,
        default=0,
        help="Shard index processed by this process. Must be in [0, num_shards).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    precompute_embeddings(
        mode=args.mode,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
    )
