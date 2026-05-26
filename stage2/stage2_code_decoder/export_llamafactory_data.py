import json
import re
from textwrap import dedent

from . import config
from .utils import read_jsonl, write_json


DEFAULT_INSTRUCTION = (
    "Generate incremental CadQuery code strictly following the given prompt. "
    "Output ONLY the new code snippet."
)


def _detect_last_result_var(code: str) -> str | None:
    matches = re.findall(r"\b(result_\d+)\b\s*=", code)
    return matches[-1] if matches else None


def build_opcad_prompt(row: dict) -> str:
    """Build the same prompt shape used by op-cad evaluation/model_call/prompt.py."""
    previous_code = str(row.get("history", "")).strip()
    operation_instruction = str(row.get("instruction", "")).strip()
    op_kind = str(row.get("op", "")).lower()
    is_modify = any(key in op_kind for key in ["fillet", "chamfer"])

    cur_var = _detect_last_result_var(previous_code)
    next_var_name = "result"

    hard_reqs = [
        "Output **only** the new CadQuery code snippet (no extra text).",
        "If previous code exists: do not recreate the base model or redefine previous variables unnecessarily.",
        "The code must be directly executable when appended to the context.",
        "Keep naming consistent with the previous steps.",
        "Do not include comments or explanations.",
        "If dimensions are unspecified, choose reasonable proportions (e.g., diameter ≈ 30%–60% of local feature diameter).",
        "For cuts from a top face, use a depth that removes the intended material **without** penetrating unintended base layers.",
        "Do **not** include comments or explanations.",
    ]
    hard_reqs_block = "\n".join(f"{idx + 1}. {req}" for idx, req in enumerate(hard_reqs))

    if not previous_code:
        linking_note = (
            "### Linking notice\n"
            "- This is the **first modeling step**.\n"
            "- After building `shape` (if applicable), set `result_0 = shape` in the **#bool** section."
        )
    else:
        linking_note = dedent(
            f"""
            ### Linking Suggestion
            - Treat **{cur_var}** as the current solid to operate on.
            - Assigning the new result to **{next_var_name}** (e.g., `{next_var_name} = ...`) to keep a clear history.
            """
        ).strip()

    plane_usage_rules = dedent(
        """
        ### Workplane and Face Selection Rules (MANDATORY)
        - **NEVER** use `.faces()` or `.face()` to select faces or workplanes.
        - **NEVER** use string shortcuts like `"XY"`, `"XZ"`, or `"YZ"` to define workplanes.
        - Always construct workplanes **explicitly** using `Plane` and `Vector`.
        Example:
        ```python
        from cadquery import Plane, Vector
        normal_vector = Vector(0.0, 0.0, 1.0)
        x_dir = Vector(1.0, 0.0, 0.0)
        origin = Vector(0.0, 0.0, 0.0)
        custom_plane = Plane(origin=origin, normal=normal_vector, xDir=x_dir)
        wp = cq.Workplane(custom_plane)
        ```
        - Any generated code containing .faces(, .face(, or "XY"/"XZ"/"YZ" strings will be rejected.
        """
    ).strip()

    shape_bool_rules = dedent(
        f"""
        ### Shape-then-Bool Rules (ENFORCED)
    - In **#shape**: Build the required feature(s) as **independent solid(s)** without referencing **{cur_var if cur_var else 'previous results'}**; if multiple bodies are created, **union** them into a single solid and assign to **shape**.
        - In **#bool**: Apply **only** one of **union** or **cut** between **{cur_var}** (the current solid) and **shape**.
             - The result assignment **must** follow one of:
               - `{next_var_name} = {cur_var}.union(shape)`
               - `{next_var_name} = {cur_var}.cut(shape)`
               - `result_0 = shape (This form is ONLY allowed if this is the first step)`
        """
    ).strip()

    modify_rules = dedent(
        """
        ### Edge-Selection and Application Rules (MANDATORY for fillet/chamfer)
        - **NEVER** chain `.fillet()` or `.chamfer()` directly after an edge selector (e.g., `.edges(...).fillet(...)`).
        - You **MUST** split the operation into two distinct steps using sequential variable names (e.g., `edges_1`, `edges_2`...).

        - **Step 1: Select Edges.**
          Select edges from the *current* result (e.g., `result_0`) and assign the **selection workplane** to a new variable (e.g., `edges_1`).
        - **Step 2: Apply Operation.**
          Create the *next* result (e.g., `result_1`) by calling `.fillet()` or `.chamfer()` on the **selected edges** (e.g., `edges_0`).

        Example:
        ```python
        # --- Fillet Operation (Following modify_rules) ---
        # Step 1: Select edges from result_0 and assign to edges_1
        edges_1 = result_0.edges("|Z")

        # Step 2: Apply operation on edges_1, to create result_1
        fillet_radius = 2.0
        result_1 = edges_1.fillet(fillet_radius)

        # --- Chamfer Operation (Continuing the sequence) ---
        # Step 1: Select edges from result_1 and assign to edges_2
        edges_2 = result_1.edges("<Z")

        # Step 2: Apply operation on edges_2, to create result_2
        chamfer_distance = 1.0
        result_2 = edges_2.chamfer(chamfer_distance)
        ```
        """
    ).strip()

    sections = [
        (
            "### Role\n"
            "You are an expert CAD modeling assistant specialized in CadQuery.\n"
            "Generate ONLY the incremental CadQuery code needed to perform the requested operation, "
            "as a continuation of the provided previous code context."
        ),
        f"""### Context (already executed Python code)
```python
{previous_code if previous_code else '# No previous code — this is the first modeling step.'}
```""",
        f"""### Instruction
Perform the following operation **as a continuation** of the existing model:
> {operation_instruction}
""",
        linking_note,
    ]

    if not is_modify:
        sections.append(plane_usage_rules)
    sections.append("### Hard Requirements\n" + hard_reqs_block)

    if is_modify:
        sections.append(modify_rules)
        sections.append(
            dedent(
                """
                ### Output Format (STRICT)
                ```python
                #edges select
                {generated_edges_select_code}
                #operation
                {generated_operation_code}

                #edges select
                {generated_edges_select_code}
                #operation
                {generated_operation_code}
                ...
                """
            ).strip()
        )
    else:
        sections.append(shape_bool_rules)
        sections.append(
            dedent(
                """
                ### Output Format (STRICT)
                ```python
                #shape
                {generated_shape_code}
                #bool
                {generated_bool_code}
                """
            ).strip()
        )

    return dedent("\n\n".join(sections)).strip()


def _export_one(exp_cfg: dict) -> None:
    train_rows = read_jsonl(config.TRAIN_MANIFEST)
    test_rows = read_jsonl(config.TEST_MANIFEST)
    if not train_rows:
        raise RuntimeError(f"empty train manifest: {config.TRAIN_MANIFEST}")
    if not test_rows:
        raise RuntimeError(f"empty test manifest: {config.TEST_MANIFEST}")

    out_dir = config.LLAMAFACTORY_DATA_DIR / exp_cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    def convert(row):
        return {
            "instruction": DEFAULT_INSTRUCTION,
            "input": build_opcad_prompt(row),
            "output": row["target_code"],
        }

    train_data = [convert(row) for row in train_rows]
    test_data = [convert(row) for row in test_rows]
    if not train_data:
        raise RuntimeError(f"empty exported train data for {exp_cfg['name']}")
    if not test_data:
        raise RuntimeError(f"empty exported test data for {exp_cfg['name']}")

    train_path = out_dir / "train.json"
    test_path = out_dir / "test.json"

    def write_nonempty_json(path, rows):
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        loaded = json.loads(tmp_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list) or not loaded:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"refusing to write empty data: {path}")
        tmp_path.replace(path)

    write_nonempty_json(train_path, train_data)
    write_nonempty_json(test_path, test_data)

    dataset_info_path = config.LLAMAFACTORY_DATA_DIR / "dataset_info.json"
    dataset_info = {}
    if dataset_info_path.exists():
        dataset_info = json.loads(dataset_info_path.read_text(encoding="utf-8"))
    dataset_info[exp_cfg["name"]] = {
        "file_name": f"{exp_cfg['name']}/train.json",
        "columns": {"prompt": "instruction", "query": "input", "response": "output"},
    }
    write_json(dataset_info_path, dataset_info)
    print(f"exported {exp_cfg['name']} train={len(train_data)} test={len(test_data)} -> {out_dir}")


def export_llamafactory_data() -> None:
    config.ensure_output_dirs()
    _export_one(config.STAGE2_QWEN_Q1)
    _export_one(config.STAGE2_LLAMA_L1)


if __name__ == "__main__":
    export_llamafactory_data()
