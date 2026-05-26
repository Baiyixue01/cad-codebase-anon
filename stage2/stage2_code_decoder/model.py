import torch
from torch import nn

from . import config


class HighlightProjector(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int, num_soft_tokens: int):
        super().__init__()
        self.num_soft_tokens = num_soft_tokens
        self.hidden_size = hidden_size
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_size * num_soft_tokens),
        )

    def forward(self, z_highlight: torch.Tensor) -> torch.Tensor:
        soft_tokens = self.net(z_highlight)
        return soft_tokens.view(-1, self.num_soft_tokens, self.hidden_size)


def resolve_torch_dtype() -> torch.dtype:
    if config.PRECISION == "bf16":
        return torch.bfloat16
    if config.PRECISION == "fp16":
        return torch.float16
    return torch.float32


def create_lora_model(base_model_name: str, adapter_path=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=resolve_torch_dtype(),
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if adapter_path is not None:
        return PeftModel.from_pretrained(model, adapter_path, is_trainable=True)

    target_modules = config.LORA_TARGET_MODULES
    module_names = {name.split(".")[-1] for name, _ in model.named_modules()}
    if not any(module in module_names for module in target_modules):
        target_modules = config.LORA_FALLBACK_TARGET_MODULES
        print(f"falling back to LoRA target modules: {target_modules}")

    lora_config = LoraConfig(
        r=config.LORA_RANK,
        lora_alpha=config.LORA_ALPHA,
        target_modules=target_modules,
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora_config)
