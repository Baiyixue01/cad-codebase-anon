import ast
import csv
import difflib
import json
import re

from . import config
from .utils import read_jsonl


def _has_explanation(text: str) -> bool:
    lowered = text.lower()
    markers = ["here is", "explanation", "the code", "```", "下面", "解释"]
    return any(marker in lowered for marker in markers)


def _eval_row(row: dict) -> dict:
    code = row.get("generated_code", "") or ""
    target = row.get("target_code", "") or ""
    step_id = int(row.get("step_id", 0))
    try:
        ast.parse(code)
        syntax_ok = True
    except SyntaxError:
        syntax_ok = False
    result_var = f"result_{step_id}"
    previous_var = f"result_{step_id - 1}"
    return {
        "sample_id": row["sample_id"],
        "group_index": row["group_index"],
        "step_id": step_id,
        "syntax_ok": syntax_ok,
        "result_var_ok": result_var in code,
        "uses_previous_result": True if step_id <= 0 else previous_var in code,
        "empty_output": len(code.strip()) == 0,
        "has_explanation": _has_explanation(code),
        "exact_match": code.strip() == target.strip(),
        "edit_similarity": difflib.SequenceMatcher(None, code.strip(), target.strip()).ratio(),
        "exec_ok": None,
        "step_output_exists": None,
        "predicted_step_path": "",
        "error_message": "",
    }


def _rate(rows: list[dict], key: str) -> float:
    if not rows:
        return 0.0
    values = [row[key] for row in rows if row[key] is not None]
    if not values:
        return 0.0
    return sum(bool(value) for value in values) / len(values)


def evaluate_experiment(exp_cfg: dict) -> None:
    generations = read_jsonl(exp_cfg["generations"])
    details = [_eval_row(row) for row in generations]
    summary = {
        "experiment": exp_cfg["name"],
        "base_model": exp_cfg["model_type"],
        "condition_type": exp_cfg["condition_type"],
        "embedding_source": exp_cfg["embedding_source"],
        "num_samples": len(details),
        "syntax_ok_rate": _rate(details, "syntax_ok"),
        "result_var_ok_rate": _rate(details, "result_var_ok"),
        "uses_previous_result_rate": _rate(details, "uses_previous_result"),
        "empty_output_rate": _rate(details, "empty_output"),
        "has_explanation_rate": _rate(details, "has_explanation"),
        "exec_ok_rate": _rate(details, "exec_ok"),
        "exact_match_rate": _rate(details, "exact_match"),
        "avg_edit_similarity": sum(row["edit_similarity"] for row in details) / max(1, len(details)),
        "pass1": _rate(details, "exec_ok"),
    }
    exp_cfg["eval_summary"].write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with exp_cfg["eval_details"].open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(details[0].keys()) if details else [
            "sample_id",
            "group_index",
            "step_id",
            "syntax_ok",
            "result_var_ok",
            "uses_previous_result",
            "empty_output",
            "has_explanation",
            "exact_match",
            "edit_similarity",
            "exec_ok",
            "step_output_exists",
            "predicted_step_path",
            "error_message",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(details)
    print(f"evaluated {exp_cfg['name']} -> {exp_cfg['eval_summary']}")


def evaluate_all() -> None:
    for exp_cfg in config.EXPERIMENTS:
        if exp_cfg["generations"].exists():
            evaluate_experiment(exp_cfg)


if __name__ == "__main__":
    evaluate_all()

