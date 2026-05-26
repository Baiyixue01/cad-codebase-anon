#!/usr/bin/env python3
"""Render CAD-Editor converted add examples into CAD-JEPA image/manifest assets.

The input is the converted folder produced from CAD-Editor token data:

    json_2_cadquery_ce/
        original/<edited_pic_name>_original.py
        edited/<edited_pic_name>_edited.py
        delta/<edited_pic_name>_delta.py

For each manifest row this script writes:

    <output_root>/<group_index>/step1/previous_model_grid.png
    <output_root>/<group_index>/step1/location.png
    <output_root>/<group_index>/step1/original.stl
    <output_root>/<group_index>/step1/delta.stl

and a Stage2-style raw JSONL with history=original code and target_code=delta
code. Rendering is fully headless: CadQuery exports STL and matplotlib renders
the mesh via trimesh.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import runpy
import sys
import traceback
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/path/to/project/CAD-Editor/data")
    p.add_argument("--manifest", default="cad_editor_2_json/manifest.jsonl")
    p.add_argument("--code-dir", default="json_2_cadquery_ce")
    p.add_argument("--output-root", default="/path/to/data/CAD/cad_editor_add_render_data")
    p.add_argument("--raw-stage2-out", default="/path/to/project/CAD-Editor/data/cad_editor_add_stage2_raw.jsonl")
    p.add_argument("--audit-out", default="/path/to/project/CAD-Editor/data/cad_editor_add_render_audit.jsonl")
    p.add_argument("--type", default="add")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--image-size", type=int, default=768)
    return p.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_code(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    # The generated snippets sometimes rely on Vector imported from cadquery.
    if "import cadquery as cq" not in text:
        text = "import cadquery as cq\nfrom cadquery import Plane, Vector\n" + text
    return text


def find_cadquery_result(ns: dict[str, Any]) -> Any:
    result_keys = sorted(
        [k for k in ns if k.startswith("result_") and k.split("_", 1)[1].isdigit()],
        key=lambda x: int(x.split("_", 1)[1]),
    )
    for key in reversed(result_keys):
        value = ns.get(key)
        if value is not None:
            return value
    for key in ("result", "shape"):
        value = ns.get(key)
        if value is not None:
            return value
    raise ValueError("no CadQuery result variable found")


def export_stl_from_code(code_path: Path, stl_path: Path) -> None:
    import cadquery as cq

    stl_path.parent.mkdir(parents=True, exist_ok=True)
    # Execute in an isolated namespace but provide common aliases.
    ns: dict[str, Any] = {"cq": cq}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(load_code(code_path), str(code_path), "exec"), ns, ns)
    result = find_cadquery_result(ns)
    cq.exporters.export(result, str(stl_path))


def mesh_faces(stl_path: Path) -> np.ndarray:
    mesh = trimesh.load_mesh(stl_path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    vertices = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=int)
    return vertices[faces]


def set_axes_equal(ax: Any, points: np.ndarray) -> None:
    flat = points.reshape(-1, 3)
    mins = flat.min(axis=0)
    maxs = flat.max(axis=0)
    centers = (mins + maxs) / 2.0
    radius = float((maxs - mins).max() / 2.0)
    if not math.isfinite(radius) or radius <= 0:
        radius = 1.0
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)


def render_meshes(
    meshes: list[tuple[np.ndarray, str, float]],
    output_path: Path,
    image_size: int,
    elev: float = 24.0,
    azim: float = -48.0,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(image_size / 100, image_size / 100), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    all_faces = []
    for faces, color, alpha in meshes:
        all_faces.append(faces)
        collection = Poly3DCollection(
            faces,
            facecolors=color,
            edgecolors=(0.15, 0.15, 0.15, 0.22),
            linewidths=0.18,
            alpha=alpha,
        )
        ax.add_collection3d(collection)
    set_axes_equal(ax, np.concatenate(all_faces, axis=0))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    plt.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(output_path, facecolor="white", bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def row_stem(row: dict[str, Any]) -> str:
    edited = str(row.get("edited_pic_name") or "").strip()
    if edited:
        return edited
    original = str(row.get("original_pic_name") or "").strip()
    return original.replace("_origInput", "")


def code_paths(code_root: Path, stem: str) -> tuple[Path, Path, Path]:
    return (
        code_root / "original" / f"{stem}_original.py",
        code_root / "edited" / f"{stem}_edited.py",
        code_root / "delta" / f"{stem}_delta.py",
    )


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    manifest_path = data_root / args.manifest
    code_root = data_root / args.code_dir
    output_root = Path(args.output_root)

    stage2_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    candidates = [r for r in read_jsonl(manifest_path) if str(r.get("type")) == args.type]
    if args.limit:
        candidates = candidates[: args.limit]

    for index, row in enumerate(candidates):
        stem = row_stem(row)
        source_index = int(row.get("index", index))
        group_index = f"{source_index:06d}_{stem}"
        step_id = 1
        sample_id = f"{group_index}_step{step_id}"
        out_dir = output_root / group_index / f"step{step_id}"
        previous_png = out_dir / "previous_model_grid.png"
        location_png = out_dir / "location.png"
        original_stl = out_dir / "original.stl"
        delta_stl = out_dir / "delta.stl"
        original_py, _edited_py, delta_py = code_paths(code_root, stem)

        status = "ok"
        detail = ""
        try:
            if not original_py.exists() or not delta_py.exists():
                missing = [str(p) for p in (original_py, delta_py) if not p.exists()]
                raise FileNotFoundError(", ".join(missing))
            if not (args.skip_existing and previous_png.exists() and location_png.exists()):
                export_stl_from_code(original_py, original_stl)
                export_stl_from_code(delta_py, delta_stl)
                original_faces = mesh_faces(original_stl)
                delta_faces = mesh_faces(delta_stl)
                render_meshes([(original_faces, "#8aa0c8", 1.0)], previous_png, args.image_size)
                render_meshes(
                    [
                        (original_faces, "#c8c8c8", 0.18),
                        (delta_faces, "#5969c8", 0.95),
                    ],
                    location_png,
                    args.image_size,
                )

            stage2_rows.append(
                {
                    "sample_id": sample_id,
                    "group_index": group_index,
                    "step_id": step_id,
                    "split": "train",
                    "op": "add",
                    "operation": "add",
                    "instruction": str(row.get("instruction", "")),
                    "history": load_code(original_py),
                    "target_code": load_code(delta_py),
                    "previous_model_image": str(previous_png),
                    "highlight_image": str(location_png),
                    "source_original_code": str(original_py),
                    "source_delta_code": str(delta_py),
                    "source_manifest_index": source_index,
                    "source_stem": stem,
                }
            )
        except Exception as exc:  # keep batch moving and make failures inspectable
            status = "failed"
            detail = f"{type(exc).__name__}: {exc}"
            traceback.print_exc(file=sys.stderr)

        audit_rows.append(
            {
                "sample_id": sample_id,
                "stem": stem,
                "status": status,
                "detail": detail,
                "previous_model_image": str(previous_png),
                "highlight_image": str(location_png),
                "original_code": str(original_py),
                "delta_code": str(delta_py),
            }
        )
        print(f"[{index + 1}/{len(candidates)}] {sample_id} {status}", flush=True)

    write_jsonl(Path(args.raw_stage2_out), stage2_rows)
    write_jsonl(Path(args.audit_out), audit_rows)
    ok = sum(1 for r in audit_rows if r["status"] == "ok")
    print(
        json.dumps(
            {
                "input_rows": len(candidates),
                "rendered_ok": ok,
                "failed": len(audit_rows) - ok,
                "raw_stage2_out": args.raw_stage2_out,
                "audit_out": args.audit_out,
                "output_root": str(output_root),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
