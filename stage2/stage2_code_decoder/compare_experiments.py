import csv
import json

from . import config


FIELDS = [
    "experiment",
    "base_model",
    "condition_type",
    "embedding_source",
    "syntax_ok_rate",
    "result_var_ok_rate",
    "exec_ok_rate",
    "pass1",
    "exact_match_rate",
    "avg_edit_similarity",
    "num_samples",
]


def compare_experiments() -> None:
    rows = []
    for exp_cfg in config.EXPERIMENTS:
        if not exp_cfg["eval_summary"].exists():
            continue
        summary = json.loads(exp_cfg["eval_summary"].read_text(encoding="utf-8"))
        rows.append({field: summary.get(field, "") for field in FIELDS})
    config.COMPARE_CSV.parent.mkdir(parents=True, exist_ok=True)
    with config.COMPARE_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows -> {config.COMPARE_CSV}")


if __name__ == "__main__":
    compare_experiments()

