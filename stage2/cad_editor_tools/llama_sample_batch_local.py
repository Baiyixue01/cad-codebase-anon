import argparse
import json
from pathlib import Path

import torch
import transformers
from peft import PeftModel
from tqdm import tqdm


DEFAULT_PAD_TOKEN = "[PAD]"
DEFAULT_EOS_TOKEN = "</s>"
DEFAULT_BOS_TOKEN = "<s>"
DEFAULT_UNK_TOKEN = "<unk>"


def smart_tokenizer_and_embedding_resize(special_tokens_dict, llama_tokenizer, model):
    num_new_tokens = llama_tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(llama_tokenizer))
    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data
        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg


def prepare_model_and_tokenizer(args):
    pipeline = transformers.pipeline(
        "text2text-generation",
        model=args.base_model_path,
        model_kwargs={"torch_dtype": torch.bfloat16},
        device_map="auto",
    )
    tokenizer = pipeline.tokenizer
    model = pipeline.model
    model.eval()

    special_tokens_dict = {}
    if tokenizer.pad_token is None:
        special_tokens_dict["pad_token"] = DEFAULT_PAD_TOKEN
    if tokenizer.eos_token is None:
        special_tokens_dict["eos_token"] = DEFAULT_EOS_TOKEN
    if tokenizer.bos_token is None:
        special_tokens_dict["bos_token"] = DEFAULT_BOS_TOKEN
    if tokenizer.unk_token is None:
        special_tokens_dict["unk_token"] = DEFAULT_UNK_TOKEN
    smart_tokenizer_and_embedding_resize(special_tokens_dict, tokenizer, model)
    tokenizer.padding_side = "left"

    model = PeftModel.from_pretrained(model, args.model_path, device_map="auto")
    model.eval()
    return model, tokenizer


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


def get_output_field_name(task_type):
    if task_type == "mask":
        return "output_mask"
    if task_type == "infill":
        return "output_infill"
    raise ValueError(f"Unknown task: {task_type}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_type", required=True, choices=["mask", "infill"])
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--base_model_path", default="/path/to/data/inference_model/Llama-3.1-8B-Instruct")
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--out_path", required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows = read_rows(args.data_path)
    if args.limit:
        rows = rows[: args.limit]
    if args.task_type == "infill":
        rows = [row for row in rows if row.get("output_mask")]

    model, tokenizer = prepare_model_and_tokenizer(args)
    output_field = get_output_field_name(args.task_type)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for start in tqdm(range(0, len(rows), args.batch_size), desc=args.task_type):
            batch_rows = rows[start : start + args.batch_size]
            prompts = [
                get_prompt_template(args.task_type, row, row["instruction"])
                for row in batch_rows
            ]
            batch = tokenizer(prompts, return_tensors="pt", padding=True)
            batch = {key: value.cuda() for key, value in batch.items()}
            input_width = batch["input_ids"].shape[1]
            with torch.no_grad():
                generated = model.generate(
                    **batch,
                    do_sample=True,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    repetition_penalty=1.3,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            decoded = tokenizer.batch_decode(
                generated[:, input_width:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for row, text in zip(batch_rows, decoded):
                out = dict(row)
                out[output_field] = text
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
