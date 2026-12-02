"""Label images with X-AnyLabeling, offline.

Workflow of `detect label FOLDER`:
1. Write FOLDER/classes.txt (the label list the app offers).
2. Show existing YOLO .txt labels in the app (converted to X-AnyLabeling .json).
3. Optionally pre-label unlabeled images with a YOLO model, so you only correct boxes.
4. Open X-AnyLabeling with update checks off and its settings kept inside the project.
5. When the app closes, convert every .json to a YOLO .txt label for `detect dataset split`.

X-AnyLabeling saves one .json per image next to the image. The .json files are the source of truth while
labeling; the .txt files are regenerated from them.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
from pathlib import Path

from . import env
from .datasets import _find_pairs, _read_names

LABEL_VENV = env.ROOT / ".venv-label"
WORK_DIR = env.ROOT / ".labeler"   # X-AnyLabeling settings (.xanylabelingrc) and its data folder
XLABEL_VERSION = "4.3.4"


def labeler_exe() -> Path:
    exe = LABEL_VENV / ("Scripts/xanylabeling.exe" if platform.system() == "Windows" else "bin/xanylabeling")
    if not exe.is_file():
        if platform.system() != "Windows":
            raise SystemExit("The labeling tool is bundled for Windows only. Label on a Windows PC, then copy the "
                             "folder (images + .txt labels) here.")
        raise SystemExit("Labeling tool not installed. Run: powershell -ExecutionPolicy Bypass -File "
                         "scripts\\setup_windows.ps1")
    return exe


# --------------------------------------------------------------------------------------------- classes
def resolve_classes(folder: Path, classes: list[str] | None, model_names: list[str] | None) -> list[str]:
    """--classes, else the folder's classes.txt, else the model's classes; written to folder/classes.txt."""
    existing = _read_names(folder)
    if classes and existing and classes != existing:
        raise SystemExit(
            f"{folder / 'classes.txt'} already lists {existing}, but --classes gives {classes}.\n"
            "Changing the class list of labeled images changes the meaning of their class ids. Edit classes.txt "
            "by hand if you really want this (add new classes at the end only)."
        )
    names = classes or existing or model_names
    if not names:
        raise SystemExit("No class names. Pass --classes tomato pepper ... (or put a classes.txt in the folder).")
    if len(set(names)) != len(names):
        raise SystemExit(f"Duplicate class names: {names}")
    (folder / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    return names


# --------------------------------------------------------------------------------------------- json <-> txt
def _image_size(img: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(img) as im:
        return im.size


def _xlabel(img: Path, shapes: list[dict], size: tuple[int, int]) -> dict:
    return {
        "version": XLABEL_VERSION,
        "flags": {},
        "checked": False,
        "shapes": shapes,
        "imagePath": img.name,
        "imageData": None,
        "imageHeight": size[1],
        "imageWidth": size[0],
    }


def _rect(label: str, x1: float, y1: float, x2: float, y2: float, score: float | None = None) -> dict:
    return {
        "label": label,
        "score": score,
        "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        "group_id": None,
        "description": "" if score is None else "pre-label",
        "difficult": False,
        "shape_type": "rectangle",
        "flags": {},
        "attributes": {},
    }


def _json_path(img: Path) -> Path:
    return img.with_suffix(".json")


def txt_to_json(folder: Path, names: list[str]) -> int:
    """Create .json from existing YOLO .txt labels so they appear in the app. Returns the number converted."""
    n = 0
    for img, txt, _ in _find_pairs(folder):
        js = _json_path(img)
        if js.exists() or not txt.is_file():
            continue
        w, h = _image_size(img)
        shapes = []
        for line in txt.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            cls, cx, cy, bw, bh = int(float(p[0])), *map(float, p[1:5])
            label = names[cls] if 0 <= cls < len(names) else str(cls)
            shapes.append(_rect(label, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        js.write_text(json.dumps(_xlabel(img, shapes, (w, h)), indent=2), encoding="utf-8")
        n += 1
    return n


def _bbox(shape: dict) -> tuple[float, float, float, float] | None:
    pts = shape.get("points") or []
    if not pts:
        return None
    if shape.get("shape_type") == "circle" and len(pts) >= 2:
        (cx, cy), (ex, ey) = pts[0], pts[1]
        r = ((ex - cx) ** 2 + (ey - cy) ** 2) ** 0.5
        return cx - r, cy - r, cx + r, cy + r
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def json_to_txt(folder: Path, names: list[str]) -> dict:
    """Write a YOLO .txt for every image that has a .json (boxes from any shape type). Returns statistics."""
    index = {n: i for i, n in enumerate(names)}
    stats = {"images": 0, "labeled": 0, "boxes": 0, "empty": 0, "unlabeled": 0, "unknown": {}}
    for img, txt, _ in _find_pairs(folder):
        stats["images"] += 1
        js = _json_path(img)
        if not js.is_file():
            stats["unlabeled"] += 1
            continue
        data = json.loads(js.read_text(encoding="utf-8"))
        w = data.get("imageWidth") or 0
        h = data.get("imageHeight") or 0
        if w <= 0 or h <= 0:
            w, h = _image_size(img)
        lines = []
        for shape in data.get("shapes", []):
            label = shape.get("label")
            if label not in index:
                stats["unknown"][label] = stats["unknown"].get(label, 0) + 1
                continue
            box = _bbox(shape)
            if box is None:
                continue
            x1, y1 = max(0.0, box[0]), max(0.0, box[1])
            x2, y2 = min(float(w), box[2]), min(float(h), box[3])
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            lines.append(f"{index[label]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        txt.parent.mkdir(parents=True, exist_ok=True)
        txt.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        stats["labeled"] += 1
        stats["boxes"] += len(lines)
        stats["empty"] += not lines
    return stats


# --------------------------------------------------------------------------------------------- pre-labeling
def prelabel(folder: Path, names: list[str], model, model_path: str, conf: float, imgsz: int | None,
             device: str | None, overwrite: bool) -> int:
    """Write .json pre-labels for images that have no labels yet (all images with overwrite). Returns count."""
    lookup = {str(v).lower(): k for k, v in model.names.items()}
    usable = {lookup[n.lower()]: n for n in names if n.lower() in lookup}
    if not usable:
        raise SystemExit(
            f"The model knows none of the classes {names}.\nModel classes: {list(model.names.values())}\n"
            "Use a model trained on these classes (for example an earlier run), or label without --model."
        )
    missing = [n for n in names if n.lower() not in lookup]
    if missing:
        print(f"Note: the model has no class {missing}; label those by hand.")

    todo = [img for img, txt, _ in _find_pairs(folder)
            if overwrite or not (_json_path(img).exists() or txt.is_file())]
    if not todo:
        print("Pre-labeling: every image already has labels (use --overwrite to redo them).")
        return 0
    print(f"Pre-labeling {len(todo)} images with {model_path} (conf >= {conf}) ...")
    kw = {"conf": conf, "classes": sorted(usable), "verbose": False, "stream": True}
    if imgsz:
        kw["imgsz"] = imgsz
    if device:
        kw["device"] = device
    n = 0
    for i in range(0, len(todo), 32):  # small batches keep memory flat on large folders
        for res in model.predict([str(p) for p in todo[i : i + 32]], **kw):
            img = Path(res.path)
            h, w = res.orig_shape
            shapes = [
                _rect(usable[int(c)], *map(float, box), score=round(float(s), 4))
                for box, c, s in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist())
            ]
            _json_path(img).write_text(json.dumps(_xlabel(img, shapes, (w, h)), indent=2), encoding="utf-8")
            n += 1
    return n


def _onnx_end2end(onnx: Path) -> bool | None:
    """True for the NMS-free output (1, max_det, 6), False for the raw (1, 4 + classes, anchors) output."""
    import onnx as onnx_lib

    try:
        dims = [d.dim_value for d in onnx_lib.load(str(onnx), load_external_data=False)
                .graph.output[0].type.tensor_type.shape.dim]
    except Exception:
        return None
    return len(dims) == 3 and dims[2] == 6


def model_display_name(model_path: str) -> str:
    """Run name for runs/<task>/<run>/weights/best.pt, else the file stem (yolo26n)."""
    pt = Path(model_path).resolve()
    in_run = pt.parent.name == "weights" and pt.parent != (env.ROOT / "weights").resolve()
    return pt.parent.parent.name if in_run else pt.stem


def write_assist_config(model_path: str, model, names: list[str]) -> Path:
    """Export the model to ONNX and write an X-AnyLabeling config for its in-app AI assist (Ctrl+A).

    The assist only proposes the model classes that are also in the folder's classes.txt (`names`)."""
    pt = Path(model_path)
    onnx = pt.with_suffix(".onnx")
    if not onnx.is_file() or onnx.stat().st_mtime < pt.stat().st_mtime or not _onnx_end2end(onnx):
        print(f"Exporting {pt.name} to ONNX for the in-app AI assist ...")
        # nms=False exports YOLO26's NMS-free head, the output X-AnyLabeling's yolo26 type expects.
        onnx = Path(model.export(format="onnx", nms=False, device="cpu", verbose=False))
    end2end = _onnx_end2end(onnx)
    cfg = pt.with_suffix(".xanylabeling.yaml")
    name = model_display_name(model_path)
    lines = [
        "type: yolo26",
        f"end2end: {'false' if end2end is False else 'true'}",
        # X-AnyLabeling only accepts letters, digits, ".", "_" and "-" in custom model names
        f"name: detect-{re.sub(r'[^A-Za-z0-9._-]', '_', name)}",
        "provider: detect",
        f"display_name: {json.dumps(name)}",
        f"model_path: {json.dumps(onnx.name)}",
        "conf_threshold: 0.25",
        "max_det: 300",
    ]
    # Spelled as in classes.txt (matched case-insensitively like prelabel), since the app only accepts those labels
    folder_name = {n.lower(): n for n in names}
    classes = [folder_name.get(str(v).lower(), str(v)) for _, v in sorted(model.names.items())]
    lines += ["classes:", *[f"  - {json.dumps(c)}" for c in classes]]
    if set(classes) - set(names):
        lines += ["filter_classes:", *[f"  - {json.dumps(c)}" for c in classes if c in names]]
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg


# PyYAML is only in .venv-label, so the X-AnyLabeling settings file is edited by that interpreter.
_REGISTER = r"""
import os, sys, time, yaml
rc, cfg = sys.argv[1:]
settings = {}
if os.path.isfile(rc):
    with open(rc, encoding="utf-8") as f:
        settings = yaml.safe_load(f) or {}
with open(cfg, encoding="utf-8") as f:
    model = yaml.safe_load(f)
cfg = os.path.normpath(os.path.abspath(cfg))
others = [m for m in settings.get("custom_models") or []
          if os.path.normpath(str(m.get("config_file", ""))) != cfg]
settings["custom_models"] = [{**model, "config_file": cfg, "last_used": time.time()}, *others]
with open(rc, "w", encoding="utf-8") as f:
    yaml.safe_dump(settings, f, allow_unicode=True, sort_keys=False)
"""


def register_assist_model(cfg: Path) -> bool:
    """Put the config at the top of X-AnyLabeling's AI model list, as its 'Load Custom Model' would."""
    WORK_DIR.mkdir(exist_ok=True)
    python = labeler_exe().with_name("python.exe")
    proc = subprocess.run([str(python), "-c", _REGISTER, str(WORK_DIR / ".xanylabelingrc"), str(cfg)],
                          env=_app_env(), capture_output=True, text=True)
    if proc.returncode:
        print(f"Warning: could not add the model to X-AnyLabeling's model list: {proc.stderr.strip()[-300:]}")
    return proc.returncode == 0


# --------------------------------------------------------------------------------------------- app
def _app_env() -> dict:
    run_env = dict(os.environ)
    for var in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        run_env.pop(var, None)
    run_env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return run_env


def run_app(folder: Path) -> int:
    exe = labeler_exe()
    WORK_DIR.mkdir(exist_ok=True)
    cmd = [
        str(exe),
        "--filename", str(folder),
        "--labels", str(folder / "classes.txt"),
        "--validatelabel", "exact",       # only labels from classes.txt can be used
        "--nodata",                       # do not embed image data in the .json files
        "--autosave",
        "--no-auto-update-check",
        "--work-dir", str(WORK_DIR),
    ]
    return subprocess.run(cmd, env=_app_env()).returncode
