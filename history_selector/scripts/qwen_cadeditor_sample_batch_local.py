import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_rows(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def get_prompt_template(task_type, item, instruction):
    if task_type == "mask":
        return f"""Below is a Computer-Aided Design (CAD) operation sequence, replace the parts that need to be modified with the string "<mask>" according to the editing instruction.
Original CAD Operation Sequence:
{item['original_sequence']}
Editing Instruction:
{instruction}
Masked CAD Operation Sequence:
"""
    if task_type == "infill":
        return f"""Below is the original Computer-Aided Design (CAD) operation sequence. 
Original CAD Operation Sequence:
{item['original_sequence']}

The parts that need to be modified according to the editing instruction have been replaced by the string "<mask>".
Editing Instruction:
{instruction}
Masked CAD Operation Sequence:
{item['output_mask']}

Based on the original CAD sequence, the editing instruction, and the masked sequence, generate the complete edited CAD sequence by replacing "<mask>" with the appropriate content:
"""
    raise ValueError(f"Unknown task: {task_type}")


def output_field(task_type):
    if task_type == "mask":
        return "output_mask"
    if task_type == "infill":
        return "output_infill"
    raise ValueError(f"Unknown task: {task_type}")


def load_model(base_model_path, lora_path, precision, attn_impl):
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    kwargs = {
        "torch_dtype": dtype,
        "device_map": "auto",
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl
    model = AutoModelForCausalLM.from_pretrained(base_model_path, **kwargs)
    if lora_path:
        model = PeftModel.from_pretrained(model, lora_path, device_map="auto")
    model.eval()
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_type", required=True, choices=["mask", "infill"])
    parser.add_argument("--base_model_path", required=True)
    parser.add_argument("--model_path", default="")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--out_path", required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_input_tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--precision", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--attn_impl", default="sdpa")
    args = parser.parse_args()

    rows = read_rows(args.data_path)
    if args.limit:
        rows = rows[: args.limit]
    if args.task_type == "infill":
        rows = [row for row in rows if row.get("output_mask")]

    print(f"input rows={len(rows)}", flush=True)
    model, tokenizer = load_model(args.base_model_path, args.model_path, args.precision, args.attn_impl)
    field = output_field(args.task_type)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for start in tqdm(range(0, len(rows), args.batch_size), desc=args.task_type):
            batch_rows = rows[start : start + args.batch_size]
            prompts = [get_prompt_template(args.task_type, row, row["instruction"]) for row in batch_rows]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_input_tokens,
            )
            inputs = {key: value.to(model.device) for key, value in inputs.items()}
            input_width = inputs["input_ids"].shape[1]
            gen_kwargs = {
                "max_new_tokens": args.max_new_tokens,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "do_sample": args.temperature > 0,
                "top_p": args.top_p,
                "repetition_penalty": 1.3,
            }
            if args.temperature > 0:
                gen_kwargs["temperature"] = args.temperature
            with torch.no_grad():
                generated = model.generate(**inputs, **gen_kwargs)
            decoded = tokenizer.batch_decode(
                generated[:, input_width:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for row, text in zip(batch_rows, decoded):
                out = dict(row)
                out[field] = text
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
