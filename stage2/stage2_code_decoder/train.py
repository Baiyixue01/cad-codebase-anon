import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import torch

# Avoid cuDNN SDPA/MHA graph failures seen on long Qwen2 sequences.
torch.backends.cuda.enable_cudnn_sdp(False)

from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from . import config
from .dataset import (
    Stage2ManifestDataset,
    Stage2TokenizedManifestDataset,
    build_collate_fn,
    build_tokenized_collate_fn,
)
from .model import HighlightProjector, create_lora_model, resolve_torch_dtype
from .utils import set_seed


def _gradient_accumulation_steps() -> int:
    return int(os.environ.get("GRADIENT_ACCUMULATION_STEPS", config.GRADIENT_ACCUMULATION_STEPS))


def _snapshot_config(exp_cfg: dict) -> None:
    grad_accum_steps = _gradient_accumulation_steps()
    serializable = {key: str(value) if isinstance(value, Path) else value for key, value in exp_cfg.items()}
    serializable.update(
        {
            "num_epochs": config.NUM_EPOCHS,
            "batch_size": config.BATCH_SIZE,
            "gradient_accumulation_steps": grad_accum_steps,
            "learning_rate_lora": config.LEARNING_RATE_LORA,
            "learning_rate_projector": config.LEARNING_RATE_PROJECTOR,
            "max_length": config.MAX_LENGTH,
            "num_soft_tokens": config.NUM_SOFT_TOKENS,
        }
    )
    exp_cfg["config_snapshot"].parent.mkdir(parents=True, exist_ok=True)
    exp_cfg["config_snapshot"].write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_resume_log(exp_cfg: dict, message: str, accelerator=None) -> None:
    if accelerator is not None and not accelerator.is_main_process:
        return
    timestamp = datetime.now().isoformat(timespec="seconds")
    line = f"[{timestamp}] {message}"
    print(line, flush=True)
    exp_cfg["log_dir"].mkdir(parents=True, exist_ok=True)
    with (exp_cfg["log_dir"] / "resume.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _latest_hf_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = []
    for path in output_dir.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        try:
            step = int(path.name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            continue
        checkpoints.append((step, path))
    return max(checkpoints, default=(None, None))[1]


def _train_llamafactory(exp_cfg: dict, resume: bool = False) -> None:
    yaml_path = exp_cfg["llamafactory_yaml"]
    if yaml_path is None:
        raise ValueError(f"{exp_cfg['name']} has no llamafactory yaml")
    if shutil.which("llamafactory-cli") is None:
        raise RuntimeError("llamafactory-cli not found. Activate or install LLaMA-Factory environment.")
    if not yaml_path.exists():
        raise FileNotFoundError(yaml_path)
    train_yaml = yaml_path
    temp_dir = None
    if resume:
        checkpoint_path = _latest_hf_checkpoint(exp_cfg["checkpoint_dir"])
        if checkpoint_path is None:
            _write_resume_log(
                exp_cfg,
                f"resume requested but no LLaMA-Factory checkpoint found under {exp_cfg['checkpoint_dir']}; starting fresh",
            )
        else:
            _write_resume_log(exp_cfg, f"resuming LLaMA-Factory from {checkpoint_path}")
            temp_dir = tempfile.TemporaryDirectory()
            train_yaml = Path(temp_dir.name) / yaml_path.name
            lines = yaml_path.read_text(encoding="utf-8").splitlines()
            replaced_overwrite = False
            replaced_resume = False
            output_lines = []
            for line in lines:
                key = line.split(":", 1)[0].strip()
                if key == "overwrite_output_dir":
                    output_lines.append("overwrite_output_dir: false")
                    replaced_overwrite = True
                elif key == "resume_from_checkpoint":
                    output_lines.append(f"resume_from_checkpoint: {checkpoint_path}")
                    replaced_resume = True
                elif key == "output_dir":
                    output_lines.append(f"output_dir: {exp_cfg['checkpoint_dir'].resolve()}")
                elif key == "dataset_dir":
                    output_lines.append(f"dataset_dir: {config.LLAMAFACTORY_DATA_DIR.resolve()}")
                else:
                    output_lines.append(line)
            if not replaced_overwrite:
                output_lines.append("overwrite_output_dir: false")
            if not replaced_resume:
                output_lines.append(f"resume_from_checkpoint: {checkpoint_path}")
            train_yaml.write_text("\n".join(output_lines) + "\n", encoding="utf-8")
    _snapshot_config(exp_cfg)
    try:
        subprocess.run(["llamafactory-cli", "train", str(train_yaml)], check=True)
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


def _move_batch(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def _checkpoint_every_steps() -> int:
    return int(os.environ.get("CHECKPOINT_EVERY_STEPS", "500"))


def _use_tokenized_cache() -> bool:
    return os.environ.get("USE_TOKENIZED_CACHE", "auto").lower() not in {"0", "false", "no"}


def _save_checkpoint(
    exp_cfg: dict,
    model,
    projector,
    optimizer,
    epoch: int,
    step_in_epoch: int,
    global_step: int,
    avg_loss: float,
    best_loss: float,
    is_best: bool,
    accelerator=None,
) -> None:
    if accelerator is not None and not accelerator.is_main_process:
        return
    if accelerator is not None:
        model_state_dict = accelerator.get_state_dict(model)
        model = accelerator.unwrap_model(model)
        if projector is not None:
            projector = accelerator.unwrap_model(projector)
    else:
        model_state_dict = None
    payload = {
        "epoch": epoch,
        "step_in_epoch": step_in_epoch,
        "global_step": global_step,
        "avg_loss": avg_loss,
        "best_loss": best_loss,
        "projector": projector.state_dict() if projector is not None else None,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "experiment": exp_cfg,
    }
    latest_dir = exp_cfg["checkpoint_dir"] / "latest_lora"
    model.save_pretrained(latest_dir, state_dict=model_state_dict)
    torch.save(payload, exp_cfg["latest_checkpoint"])
    if is_best:
        best_dir = exp_cfg["checkpoint_dir"] / "best_lora"
        model.save_pretrained(best_dir, state_dict=model_state_dict)
        torch.save(payload, exp_cfg["best_checkpoint"])


def _load_resume_state(
    exp_cfg: dict,
    projector,
    optimizer,
    accelerator,
    allow_no_optimizer: bool = False,
) -> dict:
    state = {
        "start_epoch": 1,
        "resume_step_in_epoch": 0,
        "global_step": 0,
        "best_loss": float("inf"),
        "loaded_optimizer": False,
    }
    checkpoint_path = exp_cfg["latest_checkpoint"]
    if not checkpoint_path.exists():
        _write_resume_log(
            exp_cfg,
            f"resume requested but missing checkpoint {checkpoint_path}; starting fresh",
            accelerator=accelerator,
        )
        return state

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    projector_state = checkpoint.get("projector")
    if projector is not None and projector_state is not None:
        projector.load_state_dict(projector_state)
    optimizer_state = checkpoint.get("optimizer")
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
        state["loaded_optimizer"] = True
    else:
        _write_resume_log(
            exp_cfg,
            f"resume checkpoint {checkpoint_path} has no optimizer state; Adam moments are reset",
            accelerator=accelerator,
        )

    epoch = int(checkpoint.get("epoch", 0))
    step_in_epoch = int(checkpoint.get("step_in_epoch", 0))
    state["global_step"] = int(checkpoint.get("global_step", 0))
    state["best_loss"] = float(checkpoint.get("best_loss", checkpoint.get("avg_loss", float("inf"))))
    if step_in_epoch > 0:
        state["start_epoch"] = max(1, epoch)
        state["resume_step_in_epoch"] = step_in_epoch
    else:
        state["start_epoch"] = max(1, epoch + 1)
    if accelerator.is_main_process:
        _write_resume_log(
            exp_cfg,
            "resume loaded: "
            f"checkpoint={checkpoint_path} epoch={epoch} step_in_epoch={step_in_epoch} "
            f"global_step={state['global_step']} optimizer={state['loaded_optimizer']}",
            accelerator=accelerator,
        )
    return state


def _custom_stage2_train(
    exp_cfg: dict, resume: bool = False, allow_no_optimizer: bool = False
) -> None:
    from accelerate import Accelerator
    from transformers import AutoTokenizer

    set_seed(config.SEED)
    grad_accum_steps = _gradient_accumulation_steps()
    mixed_precision = config.PRECISION if config.PRECISION in ["bf16", "fp16"] else "no"
    accelerator = Accelerator(
        gradient_accumulation_steps=grad_accum_steps,
        mixed_precision=mixed_precision,
    )
    device = accelerator.device
    tokenizer = AutoTokenizer.from_pretrained(exp_cfg["base_model_name"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenized_cache = Path(
        os.environ.get("TOKENIZED_TRAIN_CACHE", config.tokenized_cache_path(exp_cfg["name"], "train"))
    )
    if _use_tokenized_cache() and tokenized_cache.exists():
        if accelerator.is_main_process:
            print(f"using tokenized cache: {tokenized_cache}", flush=True)
        dataset = Stage2TokenizedManifestDataset(config.TRAIN_MANIFEST, exp_cfg, tokenized_cache)
        collate_fn = build_tokenized_collate_fn(tokenizer.pad_token_id, exp_cfg["use_highlight_embedding"])
    else:
        if accelerator.is_main_process and _use_tokenized_cache():
            print(f"tokenized cache not found, using live tokenizer: {tokenized_cache}", flush=True)
        dataset = Stage2ManifestDataset(config.TRAIN_MANIFEST, exp_cfg)
        collate_fn = build_collate_fn(tokenizer, config.MAX_LENGTH, exp_cfg["use_highlight_embedding"])
    dataloader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn,
    )

    adapter_path = exp_cfg["checkpoint_dir"] / "latest_lora"
    checkpoint_path = exp_cfg["latest_checkpoint"]
    can_resume = resume and checkpoint_path.exists() and adapter_path.exists()
    if resume and not can_resume:
        missing = []
        if not checkpoint_path.exists():
            missing.append(str(checkpoint_path))
        if not adapter_path.exists():
            missing.append(str(adapter_path))
        _write_resume_log(
            exp_cfg,
            f"resume requested but missing {', '.join(missing)}; starting fresh",
            accelerator=accelerator,
        )
    model = create_lora_model(exp_cfg["base_model_name"], adapter_path if can_resume else None)
    projector = None
    if exp_cfg["use_highlight_embedding"]:
        projector = HighlightProjector(
            config.HIGHLIGHT_EMBED_DIM,
            model.get_input_embeddings().embedding_dim,
            config.NUM_SOFT_TOKENS,
        ).to(dtype=resolve_torch_dtype())

    optimizer_param_groups = [
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": config.LEARNING_RATE_LORA}
    ]
    if projector is not None:
        optimizer_param_groups.append(
            {"params": projector.parameters(), "lr": config.LEARNING_RATE_PROJECTOR}
        )
    optimizer = torch.optim.AdamW(optimizer_param_groups, weight_decay=config.WEIGHT_DECAY)

    resume_state = None
    if can_resume:
        resume_state = _load_resume_state(
            exp_cfg, projector, optimizer, accelerator, allow_no_optimizer=allow_no_optimizer
        )

    if projector is not None:
        model, projector, optimizer, dataloader = accelerator.prepare(model, projector, optimizer, dataloader)
    else:
        model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    log_fields = ["epoch", "step", "loss", "avg_loss", "lr", "gpu_mem", "condition_type", "bad_rows"]
    if accelerator.is_main_process:
        exp_cfg["train_log"].parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if can_resume and exp_cfg["train_log"].exists() else "w"
        with exp_cfg["train_log"].open(mode, newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=log_fields).writeheader()
        _snapshot_config(exp_cfg)

    accelerator.wait_for_everyone()
    best_loss = resume_state["best_loss"] if resume_state is not None else float("inf")
    global_step = resume_state["global_step"] if resume_state is not None else 0
    start_epoch = resume_state["start_epoch"] if resume_state is not None else 1
    resume_step_in_epoch = resume_state["resume_step_in_epoch"] if resume_state is not None else 0
    if resume_step_in_epoch >= len(dataloader):
        start_epoch += 1
        resume_step_in_epoch = 0
    checkpoint_every_steps = _checkpoint_every_steps()
    for epoch in range(start_epoch, config.NUM_EPOCHS + 1):
        model.train()
        if projector is not None:
            projector.train()
        running_loss = 0.0
        processed_steps = 0
        progress = tqdm(
            dataloader,
            desc=f"{exp_cfg['name']} epoch {epoch}",
            disable=not accelerator.is_main_process,
        )
        for step, batch in enumerate(progress, start=1):
            if epoch == start_epoch and resume_step_in_epoch and step <= resume_step_in_epoch:
                continue
            accumulate_models = (model, projector) if projector is not None else (model,)
            with accelerator.accumulate(*accumulate_models):
                if projector is not None:
                    base_model = accelerator.unwrap_model(model)
                    text_embeds = base_model.get_input_embeddings()(batch["input_ids"])
                    soft_tokens = projector(batch["highlight_embeddings"].to(dtype=text_embeds.dtype))
                    inputs_embeds = torch.cat([soft_tokens, text_embeds], dim=1)
                    soft_mask = torch.ones(
                        batch["attention_mask"].shape[0],
                        config.NUM_SOFT_TOKENS,
                        dtype=batch["attention_mask"].dtype,
                        device=device,
                    )
                    attention_mask = torch.cat([soft_mask, batch["attention_mask"]], dim=1)
                    soft_labels = torch.full(
                        (batch["labels"].shape[0], config.NUM_SOFT_TOKENS),
                        -100,
                        dtype=batch["labels"].dtype,
                        device=device,
                    )
                    labels = torch.cat([soft_labels, batch["labels"]], dim=1)
                    outputs = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels)
                else:
                    outputs = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                    )
                loss = outputs.loss
                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            loss_for_log = accelerator.gather_for_metrics(loss.detach()).mean()
            global_step += 1
            processed_steps += 1
            running_loss += float(loss_for_log.cpu())
            avg_loss = running_loss / processed_steps
            if accelerator.is_main_process:
                progress.set_postfix(loss=avg_loss)
            if accelerator.is_main_process and global_step % config.LOG_EVERY_STEPS == 0:
                gpu_mem = torch.cuda.max_memory_allocated(device) / 1024**3 if torch.cuda.is_available() else 0
                with exp_cfg["train_log"].open("a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=log_fields)
                    writer.writerow(
                        {
                            "epoch": epoch,
                            "step": global_step,
                            "loss": float(loss_for_log.cpu()),
                            "avg_loss": avg_loss,
                            "lr": optimizer.param_groups[0]["lr"],
                            "gpu_mem": f"{gpu_mem:.3f}",
                            "condition_type": exp_cfg["condition_type"],
                            "bad_rows": 0,
                        }
                    )
            if checkpoint_every_steps > 0 and global_step % checkpoint_every_steps == 0:
                accelerator.wait_for_everyone()
                _save_checkpoint(
                    exp_cfg,
                    model,
                    projector,
                    optimizer,
                    epoch,
                    step,
                    global_step,
                    avg_loss,
                    best_loss,
                    False,
                    accelerator=accelerator,
                )
                accelerator.wait_for_everyone()
        avg_loss = running_loss / max(1, processed_steps)
        is_best = avg_loss < best_loss
        if is_best:
            best_loss = avg_loss
        if config.SAVE_EVERY_EPOCH or is_best:
            accelerator.wait_for_everyone()
            _save_checkpoint(
                exp_cfg,
                model,
                projector,
                optimizer,
                epoch,
                len(dataloader),
                global_step,
                avg_loss,
                best_loss,
                is_best,
                accelerator=accelerator,
            )
            accelerator.wait_for_everyone()
        resume_step_in_epoch = 0


def train_experiment(
    exp_cfg: dict, resume: bool = False, allow_no_optimizer: bool = False
) -> None:
    config.ensure_output_dirs()
    if not config.TRAIN_MANIFEST.exists():
        raise FileNotFoundError(f"missing {config.TRAIN_MANIFEST}; run build_stage2_manifest first")
    _custom_stage2_train(exp_cfg, resume=resume, allow_no_optimizer=allow_no_optimizer)


def run_experiment_cli(exp_cfg: dict) -> None:
    parser = argparse.ArgumentParser(description=f"Train {exp_cfg['name']}.")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start from scratch instead of trying to resume from the latest checkpoint.",
    )
    parser.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--allow-no-optimizer", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    train_experiment(
        exp_cfg,
        resume=not args.fresh,
        allow_no_optimizer=args.allow_no_optimizer,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one Stage 2 experiment.")
    parser.add_argument(
        "--experiment",
        choices=sorted(config.EXPERIMENTS_BY_NAME),
        default=config.STAGE2_QWEN_Q2["name"],
        help="Experiment name from stage2_code_decoder.config.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from latest_lora/latest.pt when available.")
    parser.add_argument("--allow-no-optimizer", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_experiment(
        config.EXPERIMENTS_BY_NAME[args.experiment],
        resume=args.resume,
        allow_no_optimizer=args.allow_no_optimizer,
    )
