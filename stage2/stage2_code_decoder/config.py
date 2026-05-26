from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_ROOT.parent
STAGE1_ROOT = REPO_ROOT.parent / "jepa-cad-stage1-clip"
STAGE1_PACKAGE_ROOT = STAGE1_ROOT / "jepa_stage1_clip_ablation"

OUTPUT_ROOT = PROJECT_ROOT / "outputs"
MANIFEST_DIR = OUTPUT_ROOT / "manifests"
EMBEDDING_DIR = OUTPUT_ROOT / "embeddings"
LLAMAFACTORY_DATA_DIR = OUTPUT_ROOT / "llamafactory_data"
LLAMAFACTORY_CONFIG_DIR = PROJECT_ROOT / "llamafactory_configs"
TOKENIZED_DIR = OUTPUT_ROOT / "tokenized"

TRAIN_MANIFEST = MANIFEST_DIR / "train_stage2_manifest.jsonl"
TEST_MANIFEST = MANIFEST_DIR / "test_stage2_manifest.jsonl"
GT_EMBED_DIR = EMBEDDING_DIR / "gt"
PRED_EMBED_DIR = EMBEDDING_DIR / "pred"
COMPARE_CSV = OUTPUT_ROOT / "compare_stage2_experiments.csv"

# Lab1 / remote data paths. Modify here if the prepared Stage 2 json/jsonl names differ.
RAW_STAGE2_TRAIN = Path("/path/to/project/jepa-cad-stage2-train/train_data/stage2_train.jsonl")
RAW_STAGE2_TEST = Path("/path/to/project/jepa-cad-stage2-train/train_data/stage2_test.jsonl")
RAW_STAGE2_ALL = Path("/path/to/project/jepa-cad-stage2-train/train_data/stage2_data.jsonl")
STAGE1_TRAIN_MANIFEST = STAGE1_PACKAGE_ROOT / "outputs" / "manifests" / "train_manifest.jsonl"
STAGE1_TEST_MANIFEST = STAGE1_PACKAGE_ROOT / "outputs" / "manifests" / "test_manifest.jsonl"

DEFAULT_IMAGE_ROOT = Path("/path/to/data/CAD/op_orientated_render_data")
NESTED_IMAGE_ROOT = DEFAULT_IMAGE_ROOT / "op_orientated_render_data"
IMAGE_ROOT = NESTED_IMAGE_ROOT if NESTED_IMAGE_ROOT.exists() else DEFAULT_IMAGE_ROOT
BEFORE_IMAGE_NAME = "previous_model_grid.png"
HIGHLIGHT_IMAGE_NAME = "location.png"
EMPTY_BEFORE_IMAGE = STAGE1_PACKAGE_ROOT / "outputs" / "empty_before.png"

# Data quality filters used while building Stage 2 manifests.
SKIP_OPERATION_KEYWORDS = {"chamfer", "fillet", "倒角", "圆角"}
OPERATION_FIELD_CANDIDATES = [
    "op",
    "operation",
    "operation_type",
    "type",
    "command",
    "cad_op",
]
VALIDATE_IMAGE_EXISTS = True
VALIDATE_IMAGE_CONTENT = True

STAGE1_BEST_EXP = "exp_e_dinov2_registers_giant_fusion_transformer"
STAGE1_BEST_CHECKPOINT = (
    STAGE1_PACKAGE_ROOT / "outputs" / STAGE1_BEST_EXP / "checkpoints" / "best.pt"
)
STAGE1_CONFIG_NAME = "EXP_REG_GIANT_TRANSFORMER"

DINO_REG_GIANT_MODEL_NAME = "/path/to/data/inference_model/dinov2-with-registers-giant"
HIGHLIGHT_EMBED_DIM = 1536
IMAGE_SIZE = 518
NORMALIZE_EMBEDDINGS = True
NUM_SOFT_TOKENS = 16

PRECISION = "bf16"
DEVICE = "cuda"
NUM_EPOCHS = 3
BATCH_SIZE = 1
EVAL_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 16
LEARNING_RATE_LORA = 1e-4
LEARNING_RATE_PROJECTOR = 1e-4
WEIGHT_DECAY = 1e-4
MAX_LENGTH = 32000
MAX_NEW_TOKENS = 512
SAVE_EVERY_EPOCH = True
LOG_EVERY_STEPS = 10
SEED = 42
NUM_WORKERS = 2

LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
LORA_FALLBACK_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

QWEN_MODEL_NAME = "/path/to/data/inference_model/Qwen2.5-Coder-3B-Instruct"
LLAMA_MODEL_NAME = "/path/to/data/inference_model/llama_3.1_8b_coop_sft_full"

SYSTEM_PROMPT = (
    "You are a CAD modeling assistant. Given the previous CadQuery modeling history "
    "and the current modeling instruction, output only the CadQuery code for the "
    "current step."
)
EMBEDDING_NOTICE = (
    "A predicted highlight embedding is provided as soft tokens before this text. "
    "It represents the likely spatial region and local geometry change of the current CAD operation."
)


def experiment_paths(name: str) -> dict:
    output_dir = OUTPUT_ROOT / name
    return {
        "output_dir": output_dir,
        "checkpoint_dir": output_dir / "checkpoints",
        "log_dir": output_dir / "logs",
        "generation_dir": output_dir / "generations",
        "eval_dir": output_dir / "eval",
        "latest_checkpoint": output_dir / "checkpoints" / "latest.pt",
        "best_checkpoint": output_dir / "checkpoints" / "best.pt",
        "train_log": output_dir / "logs" / "train_log.csv",
        "stdout_log": output_dir / "logs" / "stdout.log",
        "config_snapshot": output_dir / "logs" / "experiment_config.json",
        "generations": output_dir / "generations" / "test_generations.jsonl",
        "eval_summary": output_dir / "eval" / "eval_summary.json",
        "eval_details": output_dir / "eval" / "eval_details.csv",
    }


def tokenized_cache_path(experiment_name: str, split: str) -> Path:
    return TOKENIZED_DIR / f"{experiment_name}_{split}_max{MAX_LENGTH}.jsonl"


def make_exp(
    name: str,
    base_model_name: str,
    model_type: str,
    condition_type: str,
    use_highlight_embedding: bool,
    embedding_source: str | None,
    llamafactory_template: str,
    llamafactory_yaml: str | None = None,
) -> dict:
    return {
        "name": name,
        "base_model_name": base_model_name,
        "model_type": model_type,
        "condition_type": condition_type,
        "use_highlight_embedding": use_highlight_embedding,
        "embedding_source": embedding_source,
        "llamafactory_template": llamafactory_template,
        "llamafactory_yaml": (
            LLAMAFACTORY_CONFIG_DIR / llamafactory_yaml if llamafactory_yaml else None
        ),
        **experiment_paths(name),
    }


STAGE2_QWEN_Q1 = make_exp(
    "stage2_qwen25_coder_q1_no_embed",
    QWEN_MODEL_NAME,
    "qwen",
    "none",
    False,
    None,
    "qwen",
    "qwen_q1.yaml",
)
STAGE2_QWEN_Q2 = make_exp(
    "stage2_qwen25_coder_q2_gt_embed",
    QWEN_MODEL_NAME,
    "qwen",
    "gt_embed",
    True,
    "gt",
    "qwen",
)
STAGE2_QWEN_Q3 = make_exp(
    "stage2_qwen25_coder_q3_pred_embed",
    QWEN_MODEL_NAME,
    "qwen",
    "pred_embed",
    True,
    "pred",
    "qwen",
)
STAGE2_LLAMA_L1 = make_exp(
    "stage2_llama31_8b_l1_no_embed",
    LLAMA_MODEL_NAME,
    "llama",
    "none",
    False,
    None,
    "llama3",
    "llama_l1.yaml",
)
STAGE2_LLAMA_L2 = make_exp(
    "stage2_llama31_8b_l2_gt_embed",
    LLAMA_MODEL_NAME,
    "llama",
    "gt_embed",
    True,
    "gt",
    "llama3",
)
STAGE2_LLAMA_L3 = make_exp(
    "stage2_llama31_8b_l3_pred_embed",
    LLAMA_MODEL_NAME,
    "llama",
    "pred_embed",
    True,
    "pred",
    "llama3",
)

EXPERIMENTS = [
    STAGE2_QWEN_Q1,
    STAGE2_QWEN_Q2,
    STAGE2_QWEN_Q3,
    STAGE2_LLAMA_L1,
    STAGE2_LLAMA_L2,
    STAGE2_LLAMA_L3,
]
EXPERIMENTS_BY_NAME = {exp["name"]: exp for exp in EXPERIMENTS}


def ensure_output_dirs() -> None:
    for path in [MANIFEST_DIR, GT_EMBED_DIR, PRED_EMBED_DIR, LLAMAFACTORY_DATA_DIR, TOKENIZED_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    for exp in EXPERIMENTS:
        for key in ["checkpoint_dir", "log_dir", "generation_dir", "eval_dir"]:
            exp[key].mkdir(parents=True, exist_ok=True)
