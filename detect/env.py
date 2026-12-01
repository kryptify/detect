"""Keep Ultralytics inside the project folder and away from the network.

`configure()` must run before the first `import ultralytics`: Ultralytics reads its settings file and
environment variables once, at import time.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Ultralytics uses $YOLO_CONFIG_DIR/Ultralytics as its config dir (fonts + settings.json).
YOLO_CONFIG_DIR = ROOT / "vendor"
CONFIG_DIR = YOLO_CONFIG_DIR / "Ultralytics"
WEIGHTS_DIR = ROOT / "weights"
DATASETS_DIR = ROOT / "datasets"
RUNS_DIR = ROOT / "runs"
CONFIGS_DIR = ROOT / "configs"

# Settings schema used by ultralytics 8.4.x. Unknown/missing keys are filled in by Ultralytics itself.
_SETTINGS_VERSION = "0.0.8"


def configure() -> None:
    """Set environment variables and settings so Ultralytics never downloads or auto-installs anything.

    Set YOLO_OFFLINE=false before running to allow network access (for example to download extra weights).
    """
    os.environ["YOLO_CONFIG_DIR"] = str(YOLO_CONFIG_DIR)
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    write_settings()


def write_settings() -> None:
    """Point Ultralytics' datasets/weights/runs folders at this project (paths are refreshed if the folder moved)."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    file = CONFIG_DIR / "settings.json"
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    wanted = {
        "datasets_dir": str(DATASETS_DIR),
        "weights_dir": str(WEIGHTS_DIR),
        "runs_dir": str(RUNS_DIR),
        "sync": False,  # no usage analytics
    }
    if data and all(data.get(k) == v for k, v in wanted.items()):
        return
    data.setdefault("settings_version", _SETTINGS_VERSION)
    data.update(wanted)
    file.write_text(json.dumps(data, indent=2), encoding="utf-8")


def is_lfs_pointer(path: Path) -> bool:
    """True for a Git LFS pointer file left by a clone that did not download that file."""
    try:
        if not path.is_file() or path.stat().st_size > 1024:
            return False
        return path.read_bytes().startswith(b"version https://git-lfs")
    except OSError:
        return False


def resolve_model(name: str | os.PathLike) -> str:
    """Return a usable model path, looking in the project weights folder and in training run folders.

    Accepts a .pt/.onnx file, an exported *_model folder, a model YAML (train from scratch), a bare name such as
    "yolo26s" or "yolo26s.pt", or a training run folder (uses weights/best.pt inside it).
    """
    p = Path(name)
    candidates = [p]
    if not p.is_absolute():
        candidates += [ROOT / p, WEIGHTS_DIR / p]
        if not p.suffix:
            candidates += [WEIGHTS_DIR / f"{p}.pt"]
    for c in candidates:
        if c.is_dir() and (c / "weights" / "best.pt").is_file():
            return str(c / "weights" / "best.pt")
        if is_lfs_pointer(c):
            raise SystemExit(
                f"{c} was not downloaded (it is a Git LFS pointer). Run once with internet:\n"
                f'  git lfs pull --include "{c.relative_to(ROOT).as_posix() if c.is_relative_to(ROOT) else c}"'
            )
        if c.exists():
            return str(c)
    if p.suffix in {".yaml", ".yml"}:
        return str(p)  # built-in architecture config shipped inside the ultralytics package, e.g. yolo26n.yaml

    available = sorted(f.name for f in WEIGHTS_DIR.glob("*.pt") if not is_lfs_pointer(f))
    raise SystemExit(
        f"Model '{name}' not found. This project works offline, so it cannot be downloaded.\n"
        f"Bundled weights in {WEIGHTS_DIR}: {', '.join(available) or 'none'}\n"
        "Pass a file path, a run folder such as runs/train/<name>, or one of the bundled names."
    )


def resolve_data(name: str | os.PathLike) -> str:
    """Return the path of a dataset YAML: a file path, or a dataset folder name under datasets/."""
    p = Path(name)
    candidates = [p, ROOT / p, DATASETS_DIR / p, DATASETS_DIR / p / "data.yaml", p / "data.yaml"]
    for c in candidates:
        if c.is_file():
            return str(c.resolve())
    raise SystemExit(f"Dataset '{name}' not found. Pass a data.yaml path or a folder name under {DATASETS_DIR}.")
