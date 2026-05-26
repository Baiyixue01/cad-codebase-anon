import json
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from . import config
from .model import HighlightProjector, resolve_torch_dtype
from .utils import build_prompt, read_jsonl, write_jsonl


def _load_text_model(exp_cfg: dict):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(exp_cfg["base_model_name"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        exp_cfg["base_model_name"],
        torch_dtype=resolve_torch_dtype(),
        trust_remote_code=True,
    )
    lora_dir = find_adapter_dir(exp_cfg)
    if lora_dir is None:
        raise FileNotFoundError(f"no trained LoRA adapter found for {exp_cfg['name']}")
    model = PeftModel.from_pretrained(model, lora_dir)
    return tokenizer, model


def find_adapter_dir(exp_cfg: dict) -> Path | None:
    candidates = [exp_cfg["checkpoint_dir"] / "best_lora", exp_cfg["checkpoint_dir"] / "latest_lora"]
    candidates.extend(sorted(exp_cfg["checkpoint_dir"].glob("checkpoint-*"), reverse=True))
    candidates.append(exp_cfg["checkpoint_dir"])
    for candidate in candidates:
        if (candidate / "adapter_config.json").exists():
            return candidate
    return None


def _load_projector(exp_cfg: dict, model, device):
    if not exp_cfg["use_highlight_embedding"]:
        return None
    checkpoint = torch.load(exp_cfg["best_checkpoint"], map_location=device)
    projector = HighlightProjector(
        config.HIGHLIGHT_EMBED_DIM,
        model.get_input_embeddings().embedding_dim,
        config.NUM_SOFT_TOKENS,
    ).to(device=device, dtype=resolve_torch_dtype())
    projector.load_state_dict(checkpoint["projector"])
    projector.eval()
    return projector


def generate_experiment(exp_cfg: dict) -> None:
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    rows = read_jsonl(config.TEST_MANIFEST)
    tokenizer, model = _load_text_model(exp_cfg)
    model = model.to(device).eval()
    projector = _load_projector(exp_cfg, model, device)
    outputs = []
    for row in tqdm(rows, desc=f"generate {exp_cfg['name']}"):
        prompt = build_prompt(row, exp_cfg["use_highlight_embedding"])
        tokenized = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=config.MAX_LENGTH)
        tokenized = {key: value.to(device) for key, value in tokenized.items()}
        with torch.no_grad():
            if exp_cfg["use_highlight_embedding"]:
                embed_key = f"{exp_cfg['embedding_source']}_embedding_path"
                z = torch.tensor(np.load(row[embed_key]), dtype=torch.float32, device=device).unsqueeze(0)
                soft_tokens = projector(z.to(dtype=resolve_torch_dtype()))
                text_embeds = model.get_input_embeddings()(tokenized["input_ids"])
                inputs_embeds = torch.cat([soft_tokens, text_embeds], dim=1)
                soft_mask = torch.ones((1, config.NUM_SOFT_TOKENS), dtype=tokenized["attention_mask"].dtype, device=device)
                attention_mask = torch.cat([soft_mask, tokenized["attention_mask"]], dim=1)
                generated = model.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    max_new_tokens=config.MAX_NEW_TOKENS,
                    do_sample=False,
                    temperature=0.0,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                text = tokenizer.decode(generated[0], skip_special_tokens=True)
            else:
                generated = model.generate(
                    **tokenized,
                    max_new_tokens=config.MAX_NEW_TOKENS,
                    do_sample=False,
                    temperature=0.0,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                text = tokenizer.decode(generated[0][tokenized["input_ids"].shape[1] :], skip_special_tokens=True)
        outputs.append(
            {
                "sample_id": row["sample_id"],
                "group_index": row["group_index"],
                "step_id": row["step_id"],
                "instruction": row["instruction"],
                "history": row["history"],
                "target_code": row["target_code"],
                "generated_code": text.strip(),
                "condition_type": exp_cfg["condition_type"],
                "embedding_source": exp_cfg["embedding_source"],
            }
        )
    write_jsonl(exp_cfg["generations"], outputs)
    print(f"wrote {len(outputs)} generations -> {exp_cfg['generations']}")


def generate_all() -> None:
    for exp_cfg in config.EXPERIMENTS:
        if find_adapter_dir(exp_cfg) is not None:
            generate_experiment(exp_cfg)


if __name__ == "__main__":
    generate_all()
