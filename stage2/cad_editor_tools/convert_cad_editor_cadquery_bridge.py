#!/usr/bin/env python3
"""Bidirectional bridge between CAD-Editor style records and CadQuery snippets.

This script has two directions:
- to-cadquery:
    CAD-Editor records -> add cadquery_code (pass-through when already cadquery,
    token-marker fallback for CAD-Editor token sequence).
- to-cad-editor:
    CadQuery-like records -> map fields to edited_sequence/original_sequence.

Important:
- CAD-Editor token strings (line/arc/circle/<sketch_end>/<extrude_end>) are not
  directly converted to executable CadQuery in this project.
- The script marks such rows with conversion_status=token.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence


CADQUERY_HINTS = (
    "import cadquery",
    "from cadquery",
    "cq.Workplane",
    "Workplane(",
    "result = ",
)

CADEDITOR_TOKEN_MARKERS = (
    "<sketch_end>",
    "<extrude_end>",
    "<line",
    "<arc",
    "<circle",
    "<point",
    "<rect",
)


class ConvertOptions:
    input_path: str
    output_path: str
    direction: str
    source_fields: Sequence[str]
    fallback_field: str
    out_dir: Optional[str]
    include_meta_comment: bool


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Bridge CAD-Editor data and CadQuery data with explicit status tags."
    )
    p.add_argument("--input", required=True, help="Input JSON/JSONL path.")
    p.add_argument("--output", required=True, help="Output JSONL path.")
    p.add_argument(
        "--direction",
        choices=("to-cadquery", "to-cad-editor"),
        default="to-cadquery",
        help="Convert to CadQuery format or CAD-Editor format.",
    )
    p.add_argument(
        "--fields",
        default="output_infill,edited_sequence,original_sequence,cadquery_code,code",
        help="Comma-separated source fields priority for extraction.",
    )
    p.add_argument(
        "--fallback",
        default="original_sequence",
        help="Fallback field for source extraction when prioritized fields are missing.",
    )
    p.add_argument(
        "--cad-editor-target",
        default="edited_sequence",
        choices=("edited_sequence", "original_sequence"),
        help="Target field when direction=to-cad-editor.",
    )
    p.add_argument(
        "--cadquery-target",
        default="cadquery_code",
        help="Target field when direction=to-cadquery.",
    )
    p.add_argument(
        "--out-dir",
        default="",
        help="Optional directory to export generated snippets.",
    )
    p.add_argument(
        "--include-meta",
        action="store_true",
        help="Write row metadata as comments in .py output.",
    )
    p.add_argument(
        "--only-token-mark",
        action="store_true",
        help=(
            "to-cadquery mode: only mark token-style sequences and do not add other "
            "heuristics."
        ),
    )
    return p.parse_args()


def load_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    obj = json.loads(text)
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("data", "rows", "items", "manifest", "train", "test"):
            v = obj.get(key)
            if isinstance(v, list):
                return v
    raise ValueError(f"Unsupported JSON structure: {path}")


def is_cadquery_code(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in CADQUERY_HINTS)


def is_token_style(text: str) -> bool:
    return any(marker in text for marker in CADEDITOR_TOKEN_MARKERS)


def normalize_cadquery_code(text: str) -> str:
    code = text.strip()
    if not code:
        return code
    if "import cadquery as cq" not in code:
        code = "import cadquery as cq\nfrom cadquery import Plane, Vector\n" + code
    return code


def _coalesce(row: dict[str, Any], fields: Iterable[str], fallback: str = "") -> tuple[str, str]:
    for f in fields:
        v = row.get(f)
        if isinstance(v, str):
            v = v.strip()
            if v:
                return v, f
    if fallback:
        bf = row.get(fallback)
        if isinstance(bf, str) and bf.strip():
            return bf.strip(), fallback
    return "", fallback


def maybe_write_py(out_dir: Optional[Path], text: str, idx: int, row: dict[str, Any], include_meta: bool) -> str:
    if out_dir is None:
        return ""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = str(row.get("sample_id", f"sample_{idx:06d}")).replace("/", "_").replace("\\", "_")
    digest = hashlib.md5((str(idx) + text).encode("utf-8")).hexdigest()[:8]
    path = out_dir / f"{stem}_{idx:05d}_{digest}.py"

    if include_meta:
        meta = {
            k: v
            for k, v in row.items()
            if isinstance(v, (str, int, float, bool))
        }
        comment = "\n".join(f"# {k}: {json.dumps(v, ensure_ascii=False)}" for k, v in meta.items())
        text = comment + "\n\n" + text
    path.write_text(text + "\n", encoding="utf-8")
    return str(path)


def convert_to_cadquery(row: dict[str, Any], opts: ConvertOptions, idx: int) -> Optional[dict[str, Any]]:
    text, src = _coalesce(row, opts.source_fields, opts.fallback_field)
    if not text:
        return None

    out = dict(row)
    if is_cadquery_code(text):
        out[opts.cadquery_target] = normalize_cadquery_code(text)
        out["cadquery_source_field"] = src
        out["cadquery_conversion_status"] = "ok"
        out["cadquery_conversion_detail"] = "pass-through"
    elif is_token_style(text):
        out[opts.cadquery_target] = (
            "# NOTE: token-style CAD-Editor sequence detected\n"
            "# Requires CAD-Editor token -> geometry reconstruction path.\n"
            "cad_editor_sequence = '''\n" + text + "\n'''"
        )
        out["cadquery_source_field"] = src
        out["cadquery_conversion_status"] = "token"
        out["cadquery_conversion_detail"] = "token_marked"
    else:
        marker = (
            "# NOTE: unrecognized text; kept as raw payload.\n"
            "raw_payload = \"\"\"\n" + text + "\n\"\"\""
        )
        out[opts.cadquery_target] = marker
        out["cadquery_source_field"] = src
        out["cadquery_conversion_status"] = "raw"
        out["cadquery_conversion_detail"] = "passthrough_raw"

    if opts.out_dir:
        out["cadquery_code_path"] = maybe_write_py(
            Path(opts.out_dir), out[opts.cadquery_target], idx, row, opts.include_meta_comment
        )

    return out


def convert_to_cad_editor(row: dict[str, Any], opts: ConvertOptions, idx: int) -> dict[str, Any]:
    text, src = _coalesce(row, opts.source_fields, opts.fallback_field)
    if not text:
        text = ""
    out = dict(row)
    out[opts.cad_editor_target] = text

    if is_token_style(text):
        out["cad_editor_source_field"] = src
        out["cad_editor_conversion_status"] = "token"
        out["cad_editor_conversion_detail"] = "already_token"
    elif is_cadquery_code(text):
        out["cad_editor_source_field"] = src
        out["cad_editor_conversion_status"] = "unsupported"
        out["cad_editor_conversion_detail"] = "cadquery_to_token_not_available"
    else:
        out["cad_editor_source_field"] = src
        out["cad_editor_conversion_status"] = "raw"
        out["cad_editor_conversion_detail"] = "raw_text"

    if opts.out_dir:
        out["cad_editor_payload_path"] = maybe_write_py(
            Path(opts.out_dir), text or "", idx, row, opts.include_meta_comment
        )

    return out


def main() -> None:
    args = parse_args()
    options = ConvertOptions()
    options.input_path = args.input
    options.output_path = args.output
    options.direction = args.direction
    options.source_fields = [x.strip() for x in args.fields.split(",") if x.strip()]
    options.fallback_field = args.fallback
    options.out_dir = args.out_dir or None
    options.include_meta_comment = args.include_meta

    options.cadquery_target = args.cadquery_target
    options.cad_editor_target = args.cad_editor_target

    in_path = Path(args.input)
    out_path = Path(args.output)
    rows = load_rows(in_path)

    written = 0
    skipped = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                skipped += 1
                continue

            if args.direction == "to-cadquery":
                out_row = convert_to_cadquery(row, options, idx)
                if out_row is None:
                    skipped += 1
                    continue
            else:
                out_row = convert_to_cad_editor(row, options, idx)

            if options.out_dir:
                out_row.setdefault("has_cad_conversion_output", True)

            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            written += 1

    print(f"Done. converted={written}, skipped={skipped}, direction={args.direction}")


if __name__ == "__main__":
    main()
