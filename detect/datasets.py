"""Dataset helpers: build a YOLO dataset from labeled images, validate labels, generate a demo dataset."""

from __future__ import annotations

import random
import shutil
from collections import Counter
from pathlib import Path

from .env import DATASETS_DIR

IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


def _yaml():
    from ultralytics.utils import YAML

    return YAML


def write_data_yaml(dataset_dir: Path, names: list[str], has_test: bool) -> Path:
    """Write data.yaml without a 'path' key, so Ultralytics resolves the dataset relative to the YAML file."""
    data = {
        "train": "images/train",
        "val": "images/val",
        **({"test": "images/test"} if has_test else {}),
        "names": dict(enumerate(names)),
    }
    file = dataset_dir / "data.yaml"
    header = "# YOLO dataset. Image folders are relative to this file; labels live in the matching labels/ folders.\n"
    _yaml().save(file, data, header=header)
    return file


def _read_names(src: Path) -> list[str] | None:
    """Read class names from classes.txt (LabelImg / Label Studio / X-AnyLabeling) or an existing data.yaml."""
    for txt in (src / "classes.txt", src / "labels" / "classes.txt"):
        if txt.is_file():
            return [line.strip() for line in txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    for y in (src / "data.yaml", src / "dataset.yaml"):
        if y.is_file():
            names = _yaml().load(y).get("names")
            if isinstance(names, dict):
                return [names[k] for k in sorted(names)]
            if isinstance(names, list):
                return names
    return None


def _find_pairs(src: Path) -> list[tuple[Path, Path, str]]:
    """Return (image, label, output_stem) for every image under src.

    Supports both layouts: src/images/** + src/labels/** (mirrored), or labels next to images.
    """
    images_root = src / "images" if (src / "images").is_dir() else src
    labels_root = src / "labels" if (src / "images").is_dir() else src
    pairs = []
    for img in sorted(images_root.rglob("*")):
        if img.suffix.lower() not in IMAGE_SUFFIXES or not img.is_file():
            continue
        rel = img.relative_to(images_root)
        label = (labels_root / rel).with_suffix(".txt")
        stem = "_".join(rel.with_suffix("").parts)  # flatten sub-folders while keeping names unique
        pairs.append((img, label, stem))
    return pairs


def split_dataset(
    src: Path,
    name: str,
    names: list[str] | None,
    val: float = 0.2,
    test: float = 0.0,
    seed: int = 0,
    move: bool = False,
    overwrite: bool = False,
) -> Path:
    """Copy (or move) labeled images into datasets/<name>/{images,labels}/{train,val,test} and write data.yaml."""
    src = Path(src).resolve()
    if not src.is_dir():
        raise SystemExit(f"Source folder not found: {src}")
    if not 0 < val < 1 or not 0 <= test < 1 or val + test >= 1:
        raise SystemExit("--val must be in (0, 1), --test in [0, 1), and val + test < 1.")

    dst = DATASETS_DIR / name
    if dst.exists() and any(dst.iterdir()):
        if not overwrite:
            raise SystemExit(f"{dst} already exists. Use --overwrite to replace it or choose another --name.")
        shutil.rmtree(dst)

    pairs = _find_pairs(src)
    if not pairs:
        raise SystemExit(f"No images found in {src}")

    names = names or _read_names(src)
    if not names:
        max_id = -1
        for _, label, _ in pairs:
            if label.is_file():
                for line in label.read_text(encoding="utf-8").splitlines():
                    if line.split():
                        max_id = max(max_id, int(float(line.split()[0])))
        names = [f"class{i}" for i in range(max_id + 1)]
        print(f"WARNING: no classes.txt found; using placeholder names {names}. Pass --classes to set real names.")

    random.Random(seed).shuffle(pairs)
    n = len(pairs)
    n_val = max(1, round(n * val)) if n > 1 else 0
    n_test = round(n * test) if test else 0
    groups = {"val": pairs[:n_val], "test": pairs[n_val : n_val + n_test], "train": pairs[n_val + n_test :]}
    if not groups["train"]:
        raise SystemExit("Not enough images: the training split would be empty.")

    op = shutil.move if move else shutil.copy2
    for split, items in groups.items():
        if not items:
            continue
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img, label, stem in items:
            op(str(img), str(dst / "images" / split / f"{stem}{img.suffix.lower()}"))
            if label.is_file():
                op(str(label), str(dst / "labels" / split / f"{stem}.txt"))

    file = write_data_yaml(dst, names, has_test=bool(groups["test"]))
    print(f"Dataset '{name}': {len(groups['train'])} train, {len(groups['val'])} val, {len(groups['test'])} test")
    print(f"Classes: {names}")
    print(f"Wrote {file}")
    return file


def _img2label(img: Path) -> Path:
    """Same rule as Ultralytics: replace the last '/images/' path component with '/labels/'."""
    parts = list(img.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def check_dataset(data_yaml: str | Path, max_errors: int = 20) -> bool:
    """Validate a detection dataset: folders exist, label syntax, class ids, normalized coordinates."""
    data_yaml = Path(data_yaml)
    data = _yaml().load(data_yaml)
    names = data.get("names") or {}
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    nc = len(names)
    root = Path(data["path"]) if data.get("path") else data_yaml.parent
    if not root.is_absolute():
        root = (data_yaml.parent / root) if (data_yaml.parent / root).exists() else DATASETS_DIR / root

    print(f"Dataset: {data_yaml}\nRoot:    {root}\nClasses: {nc} {names}\n")
    errors: list[str] = []
    warnings: list[str] = []
    total_boxes: Counter = Counter()

    for split in SPLITS:
        entry = data.get(split)
        if not entry:
            if split in ("train", "val"):
                errors.append(f"'{split}' is missing in {data_yaml.name}")
            continue
        img_dir = root / entry
        if not img_dir.is_dir():
            errors.append(f"{split}: folder not found: {img_dir}")
            continue
        images = [p for p in img_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
        boxes: Counter = Counter()
        background = polygons = 0
        for img in images:
            try:
                label = _img2label(img)
            except ValueError:
                errors.append(f"{split}: image path has no 'images' folder: {img}")
                break
            if not label.is_file():
                background += 1
                continue
            lines = [ln.split() for ln in label.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                background += 1
            for i, vals in enumerate(lines, 1):
                where = f"{label.name}:{i}"
                if len(vals) > 5 and len(vals) % 2 == 1:
                    polygons += 1
                elif len(vals) != 5:
                    errors.append(f"{where}: expected 'class x_center y_center width height', got {len(vals)} values")
                    continue
                try:
                    cls = float(vals[0])
                    coords = [float(v) for v in vals[1:]]
                except ValueError:
                    errors.append(f"{where}: non-numeric value")
                    continue
                if cls != int(cls) or not 0 <= cls < nc:
                    errors.append(f"{where}: class id {vals[0]} is not in 0..{nc - 1}")
                    continue
                if any(c < 0 or c > 1 for c in coords):
                    errors.append(f"{where}: coordinates must be normalized to 0..1 (got {' '.join(vals[1:])})")
                if len(vals) == 5 and (coords[2] <= 0 or coords[3] <= 0):
                    errors.append(f"{where}: width/height must be > 0")
                boxes[int(cls)] += 1
        total_boxes += boxes
        per_class = ", ".join(f"{names[c] if c < nc else c}={boxes[c]}" for c in range(nc))
        print(f"{split:5s}: {len(images):5d} images, {background:4d} without objects | boxes: {per_class}")
        if not images:
            errors.append(f"{split}: no images in {img_dir}")
        if polygons:
            warnings.append(f"{split}: {polygons} polygon labels (segmentation); detection training converts them to boxes")

    for c in range(nc):
        if total_boxes[c] == 0:
            warnings.append(f"class '{names[c]}' has no labeled boxes")
        elif total_boxes[c] < 50:
            warnings.append(f"class '{names[c]}' has only {total_boxes[c]} boxes; aim for several hundred")

    for w in warnings:
        print(f"WARNING: {w}")
    for e in errors[:max_errors]:
        print(f"ERROR: {e}")
    if len(errors) > max_errors:
        print(f"... and {len(errors) - max_errors} more errors")
    print("\nOK" if not errors else f"\n{len(errors)} error(s) found")
    return not errors


def make_demo_dataset(name: str = "demo", count: int = 200, size: int = 640, seed: int = 0) -> Path:
    """Generate a synthetic two-class dataset (red 'tomato' circles, green 'pepper' ellipses) to test the pipeline."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(seed)
    src = DATASETS_DIR / f".{name}_raw"
    if src.exists():
        shutil.rmtree(src)
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir(parents=True)

    for i in range(count):
        base = rng.integers(40, 120, size=3)
        img = np.clip(base + rng.normal(0, 18, (size, size, 3)), 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (7, 7), 0)
        lines = []
        for _ in range(int(rng.integers(1, 6))):
            cls = int(rng.integers(0, 2))
            cx, cy = (int(v) for v in rng.integers(60, size - 60, 2))
            if cls == 0:  # tomato: red circle with a highlight
                r = int(rng.integers(20, 55))
                color = (int(rng.integers(10, 50)), int(rng.integers(10, 50)), int(rng.integers(170, 240)))
                cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
                cv2.circle(img, (cx - r // 3, cy - r // 3), max(2, r // 5), (200, 200, 255), -1, cv2.LINE_AA)
                pts = cv2.ellipse2Poly((cx, cy), (r, r), 0, 0, 360, 10)
            else:  # pepper: elongated green/yellow ellipse
                ax = (int(rng.integers(15, 30)), int(rng.integers(40, 80)))
                angle = int(rng.integers(0, 180))
                color = (int(rng.integers(0, 60)), int(rng.integers(150, 230)), int(rng.integers(0, 120)))
                cv2.ellipse(img, (cx, cy), ax, angle, 0, 360, color, -1, cv2.LINE_AA)
                pts = cv2.ellipse2Poly((cx, cy), ax, angle, 0, 360, 10)
            x, y, w, h = cv2.boundingRect(pts)
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, size), min(y + h, size)
            lines.append(
                f"{cls} {(x0 + x1) / 2 / size:.6f} {(y0 + y1) / 2 / size:.6f} {(x1 - x0) / size:.6f} {(y1 - y0) / size:.6f}"
            )
        cv2.imwrite(str(src / "images" / f"demo_{i:04d}.jpg"), img)
        (src / "labels" / f"demo_{i:04d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    file = split_dataset(src, name, ["tomato", "pepper"], val=0.2, test=0.1, seed=seed, move=True, overwrite=True)
    shutil.rmtree(src, ignore_errors=True)
    return file
