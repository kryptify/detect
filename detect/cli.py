"""Command line interface.

    python -m detect <command> [options] [key=value ...]

Any extra `key=value` pairs are passed straight to Ultralytics, so every YOLO argument is available
(for example `lr0=0.005 mosaic=0.5` for training or `line_width=2` for prediction).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
import time
from collections import Counter
from importlib import metadata
from pathlib import Path

from . import __version__, env


# --------------------------------------------------------------------------------------------- helpers
def _parse_value(text: str):
    low = text.lower()
    if low in ("", "none", "null"):
        return None
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    if text[:1] in "[{":
        try:
            return json.loads(text)
        except ValueError:
            pass
    return text


def _overrides(extra: list[str]) -> dict:
    out = {}
    for item in extra:
        if "=" not in item or item.startswith("-"):
            raise SystemExit(f"Unexpected argument '{item}'. Extra YOLO options must be key=value, e.g. lr0=0.005")
        key, value = item.split("=", 1)
        out[key.strip()] = _parse_value(value.strip())
    return out


def _merge(*dicts: dict) -> dict:
    """Merge left to right; None values never override."""
    out: dict = {}
    for d in dicts:
        out.update({k: v for k, v in d.items() if v is not None})
    return out


def _load_config(path: str | None) -> dict:
    if not path:
        return {}
    p = Path(path)
    for c in (p, env.ROOT / p, env.CONFIGS_DIR / p):
        if c.is_file():
            from ultralytics.utils import YAML

            return YAML.load(c) or {}
    raise SystemExit(f"Config file not found: {path}")


def _rel(path: str | Path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(env.ROOT))
    except ValueError:
        return str(p)


def _run_name(model_path: str) -> str:
    """runs/train/<name>/weights/best.pt -> <name>; anything else -> file/folder stem."""
    p = Path(model_path)
    if p.parent.name == "weights" and p.parent.parent.name:
        return p.parent.parent.name
    return p.stem.replace("_ncnn_model", "").replace("_openvino_model", "")


class _ClassNames(argparse.Action):
    """--classes tomato pepper, or --classes tomato,pepper"""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, [n.strip() for v in values for n in v.split(",") if n.strip()] or None)


def _class_ids(model, classes: list[str] | None) -> list[int] | None:
    """Accept class names or ids, e.g. --classes tomato 1."""
    if not classes:
        return None
    lookup = {str(v).lower(): k for k, v in model.names.items()}
    ids = []
    for c in classes:
        if c.isdigit():
            ids.append(int(c))
        elif c.lower() in lookup:
            ids.append(lookup[c.lower()])
        else:
            raise SystemExit(f"Unknown class '{c}'. Model classes: {list(model.names.values())}")
    return ids


def _gpu_available() -> bool:
    import warnings

    import torch

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # CUDA builds warn when no NVIDIA driver is installed
        return torch.cuda.is_available()


def _bundle() -> str:
    marker = Path(sys.prefix) / "detect-bundle.txt"
    return marker.read_text(encoding="utf-8").strip() if marker.is_file() else "unknown"


def _batch(text: str) -> int | float:
    value = float(text)
    return int(value) if value.is_integer() else value


def _version(dist: str) -> str | None:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


# --------------------------------------------------------------------------------------------- commands
def cmd_check(a, extra) -> int:
    rows: list[tuple[str, str]] = [
        ("project", str(env.ROOT)),
        ("detect", __version__),
        ("python", f"{sys.version.split()[0]} ({platform.machine()})"),
        ("os", platform.platform()),
        ("bundle", _bundle()),
    ]
    ok = True
    try:
        import torch

        cuda_build = torch.version.cuda
        rows.append(("torch", f"{torch.__version__} ({'CUDA ' + cuda_build if cuda_build else 'CPU-only build'})"))
        if _gpu_available():
            gpus = ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
            rows.append(("device", f"GPU: {gpus}"))
        else:
            note = " (CUDA build, but no NVIDIA GPU or driver found)" if cuda_build else ""
            rows.append(("device", f"CPU, {os.cpu_count()} threads{note}"))
    except Exception as e:  # noqa: BLE001
        rows.append(("torch", f"NOT WORKING: {e}"))
        if "WinError 1114" in str(e) or "WinError 126" in str(e):
            base = Path(sys._base_executable).parent
            rows.append(("", "The Visual C++ runtime is too old or missing. " + (
                f"{base} has no msvcp140.dll: copy the project folder again (complete)"
                if not (base / "msvcp140.dll").is_file()
                else "Install the latest Microsoft Visual C++ Redistributable (x64)")))
        ok = False

    for label, dist, module in (
        ("ultralytics", "ultralytics", "ultralytics"),
        ("opencv", "opencv-python", "cv2"),
        ("ncnn", "ncnn", "ncnn"),
        ("onnx", "onnx", "onnx"),
        ("onnxruntime", "onnxruntime", "onnxruntime"),
        ("pnnx", "pnnx", "pnnx"),
        ("lap", "lap", "lap"),
    ):
        found = importlib.util.find_spec(module) is not None
        rows.append((label, _version(dist) or ("installed" if found else "not installed")))
        if label == "ultralytics" and not found:
            ok = False
    if platform.system() == "Linux":
        rows.append(("picamera2", "available" if importlib.util.find_spec("picamera2") else "not available"))

    rows.append(("offline", f"YOLO_OFFLINE={os.environ.get('YOLO_OFFLINE')} YOLO_AUTOINSTALL={os.environ.get('YOLO_AUTOINSTALL')}"))
    weights = sorted(env.WEIGHTS_DIR.glob("*.pt"))
    rows.append(("weights", ", ".join(
        f"{w.name} ({'not downloaded' if env.is_lfs_pointer(w) else f'{w.stat().st_size / 1e6:.0f} MB'})" for w in weights
    ) or "none"))
    label_dist = sorted((env.ROOT / ".venv-label").glob("Lib/site-packages/x_anylabeling_cvhub-*.dist-info"))
    rows.append(("labeler", f"X-AnyLabeling {label_dist[-1].name.removesuffix('.dist-info').split('-')[1]} (.venv-label)"
                 if label_dist
                 else "not installed (Windows: run setup_windows.ps1)"))
    fonts = [f for f in ("Arial.ttf", "Arial.Unicode.ttf") if (env.CONFIG_DIR / f).is_file()]
    rows.append(("fonts", ", ".join(fonts) or "missing (labels on images may fail to draw)"))

    width = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(f"{k:<{width}}  {v}")

    if a.smoke and ok:
        from ultralytics import YOLO
        from ultralytics.utils import ASSETS

        model_path = str(env.WEIGHTS_DIR / "yolo26n.pt") if (env.WEIGHTS_DIR / "yolo26n.pt").is_file() else None
        model_path = model_path or (str(weights[0]) if weights else None)
        if not model_path:
            print("\nSmoke test skipped: no weights in weights/")
            return 1
        t = time.perf_counter()
        r = YOLO(model_path).predict(ASSETS / "bus.jpg", verbose=False)[0]
        names = Counter(r.names[int(c)] for c in r.boxes.cls.tolist())
        print(f"\nSmoke test: {Path(model_path).name} on bus.jpg -> {dict(names)} in {time.perf_counter() - t:.1f}s")
    return 0 if ok else 1


def cmd_dataset_demo(a, extra) -> int:
    from .datasets import check_dataset, make_demo_dataset

    file = make_demo_dataset(a.name, a.count, a.size, a.seed)
    print()
    return 0 if check_dataset(file) else 1


def cmd_dataset_split(a, extra) -> int:
    from .datasets import check_dataset, split_dataset

    file = split_dataset(Path(a.source), a.name, a.classes, a.val, a.test, a.seed, a.move, a.overwrite)
    print()
    return 0 if check_dataset(file) else 1


def cmd_label(a, extra) -> int:
    from . import labeling

    folder = Path(a.folder).resolve()
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")
    if not a.convert_only:
        labeling.labeler_exe()  # fail early, before slow pre-labeling, if the app is missing

    model = model_path = None
    if a.model and not a.convert_only:
        from ultralytics import YOLO

        model_path = env.resolve_model(a.model)
        model = YOLO(model_path, task="detect")
    model_names = [str(v) for _, v in sorted(model.names.items())] if model else None
    names = labeling.resolve_classes(folder, a.classes, model_names)
    print(f"Classes: {names}  ({_rel(folder / 'classes.txt')})")

    if not a.convert_only:
        shown = labeling.txt_to_json(folder, names)
        if shown:
            print(f"Opened {shown} existing YOLO label files for editing.")
        if model:
            n = labeling.prelabel(folder, names, model, _rel(model_path), a.conf, a.imgsz, a.device, a.overwrite)
            if n:
                print(f"Pre-labeled {n} images. Check every box: fix, delete or add, then go to the next image.")
            if not a.no_assist and model_path.endswith(".pt"):
                cfg = labeling.write_assist_config(model_path, model, names)
                if labeling.register_assist_model(cfg):
                    print(f"In-app AI assist: press Ctrl+A and pick '{labeling.model_display_name(model_path)}' "
                          "in the model list; then I labels the current image, Ctrl+B all images.")
                else:
                    print(f"In-app AI assist: press Ctrl+A, choose 'Load Custom Model', select {_rel(cfg)}")
        print("Opening X-AnyLabeling. Labels are saved automatically; close the window when you are done.")
        code = labeling.run_app(folder)
        if code:
            print(f"X-AnyLabeling exited with code {code}.")

    s = labeling.json_to_txt(folder, names)
    print(f"\nYOLO labels: {s['labeled']} of {s['images']} images, {s['boxes']} boxes "
          f"({s['empty']} images with no objects).")
    if s["unknown"]:
        print(f"WARNING: ignored boxes with labels not in classes.txt: {s['unknown']}")
    if s["unlabeled"]:
        print(f"Not opened in the labeler yet: {s['unlabeled']} images. `dataset split` would treat them as "
              "background images with no objects, so label them or move them out of the folder first.")
    print(f"Next: {_launcher()} dataset split {_rel(folder)} --name <dataset>")
    return 0


def cmd_dataset_check(a, extra) -> int:
    from .datasets import check_dataset

    return 0 if check_dataset(env.resolve_data(a.data)) else 1


def cmd_train(a, extra) -> int:
    from ultralytics import YOLO

    if a.resume:
        p = Path(a.resume)
        p = p if p.is_absolute() else env.ROOT / p
        last = p / "weights" / "last.pt" if p.is_dir() else p
        if not last.is_file():
            raise SystemExit(f"Checkpoint not found: {last}")
        print(f"Resuming {_rel(last)}")
        YOLO(str(last)).train(resume=True)
        return 0

    cfg = _load_config(a.config)
    data = env.resolve_data(a.data or cfg.pop("data", None) or _missing("--data"))
    cfg.pop("data", None)
    model_path = env.resolve_model(a.model or cfg.pop("model", None) or "yolo26n.pt")
    cfg.pop("model", None)
    name = a.name or f"{Path(data).parent.name}-{Path(model_path).stem}"

    cli = {"epochs": a.epochs, "imgsz": a.imgsz, "batch": a.batch, "device": a.device, "workers": a.workers,
           "patience": a.patience}
    overrides = _overrides(extra)
    device = _merge(cfg, cli, overrides).get("device")
    on_cpu = str(device).lower() == "cpu" if device not in (None, "") else not _gpu_available()

    cpu_cfg = {}
    if on_cpu and str(a.cpu_config).lower() not in ("", "none"):
        cpu_cfg = _load_config(a.cpu_config)
    args = _merge(cfg, cpu_cfg, cli, overrides)
    args.update(data=data, project=str(env.RUNS_DIR / "train"), name=name)
    if on_cpu:
        args["device"] = "cpu"
        applied = {k: args[k] for k in cpu_cfg if k in args}
        print(f"No GPU in use: training on the CPU ({os.cpu_count()} threads).")
        if cpu_cfg:
            print(f"CPU defaults from configs/{Path(a.cpu_config).name}: "
                  + ", ".join(f"{k}={v}" for k, v in applied.items()))

    print(f"Training {Path(model_path).name} on {_rel(data)}")
    model = YOLO(model_path)
    model.train(**args)

    save_dir = Path(model.trainer.save_dir)
    run = _rel(save_dir)
    cmd = _launcher()
    print(f"\nBest weights: {_rel(save_dir / 'weights' / 'best.pt')}")
    print("Next steps:")
    print(f"  validate: {cmd} val --model {run}")
    print(f"  predict:  {cmd} predict --model {run} --source <image|folder|video|0>")
    print(f"  export:   {cmd} export --model {run} --format ncnn")
    return 0


def _launcher() -> str:
    return r".\detect" if platform.system() == "Windows" else "./detect.sh"


def _missing(flag: str):
    raise SystemExit(f"{flag} is required (or set it in the config file).")


def cmd_val(a, extra) -> int:
    from ultralytics import YOLO

    model_path = env.resolve_model(a.model)
    args = _merge(
        {"data": env.resolve_data(a.data) if a.data else None, "split": a.split, "imgsz": a.imgsz,
         "batch": a.batch, "conf": a.conf, "iou": a.iou, "device": a.device},
        _overrides(extra),
    )
    args.update(project=str(env.RUNS_DIR / "val"), name=a.name or f"{_run_name(model_path)}-{a.split}")
    metrics = YOLO(model_path, task="detect").val(**args)

    box = metrics.box
    print(f"\nSummary ({a.split} split)")
    print(f"  precision {box.mp:.3f} | recall {box.mr:.3f} | mAP50 {box.map50:.3f} | mAP50-95 {box.map:.3f}")
    names = metrics.names
    if len(box.ap_class_index) > 1:
        print("  per class (mAP50 / mAP50-95):")
        for i, c in enumerate(box.ap_class_index):
            print(f"    {names[int(c)]:<20} {box.ap50[i]:.3f} / {box.ap[i]:.3f}")
    print(f"  plots and details: {_rel(metrics.save_dir)}")
    return 0


def cmd_predict(a, extra) -> int:
    from ultralytics import YOLO

    model_path = env.resolve_model(a.model)
    model = YOLO(model_path, task="detect")
    kw = _merge(
        {"conf": a.conf, "iou": a.iou, "imgsz": a.imgsz, "device": a.device, "max_det": a.max_det,
         "classes": _class_ids(model, a.classes), "show": a.show or None, "save": not a.no_save,
         "save_txt": a.save_txt or None, "save_crop": a.save_crop or None},
        _overrides(extra),
    )
    kw.update(project=str(env.RUNS_DIR / "predict"), name=a.name or _run_name(model_path))

    if a.source.lower() == "picam":
        from .camera import run_picamera

        return run_picamera(model, kw, track=a.track, width=a.cam_width, height=a.cam_height)

    if a.track:
        kw.setdefault("persist", True)
    run = model.track if a.track else model.predict
    counts: Counter = Counter()
    frames = 0
    save_dir = None
    for r in run(source=a.source, stream=True, **kw):
        frames += 1
        save_dir = r.save_dir
        counts.update(r.names[int(c)] for c in r.boxes.cls.tolist())

    print(f"\nProcessed {frames} image(s)/frame(s). Detections: {dict(counts) or 'none'}")
    if kw.get("save") and save_dir:
        print(f"Results saved to {_rel(save_dir)}")
    return 0


def cmd_export(a, extra) -> int:
    from ultralytics import YOLO

    model_path = env.resolve_model(a.model)
    kw = _merge(
        {"format": a.format, "imgsz": a.imgsz, "half": a.half or None, "int8": a.int8 or None,
         "device": a.device or "cpu", "batch": a.batch},
        _overrides(extra),
    )
    out = YOLO(model_path).export(**kw)
    print(f"\nExported: {_rel(out)}")
    print(f"Run it with:  {_launcher()} predict --model {_rel(out)} --source <image|folder|video|0|picam>")
    return 0


# --------------------------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="detect",
        description="Offline custom object detection with YOLO26. Extra key=value pairs are passed to Ultralytics.",
    )
    sub = p.add_subparsers(title="commands", metavar="<command>")

    s = sub.add_parser("check", help="show environment, devices, bundled weights")
    s.add_argument("--smoke", action="store_true", help="also run a quick test prediction")
    s.set_defaults(func=cmd_check, overrides=False)

    ds = sub.add_parser("dataset", help="create, split and validate datasets").add_subparsers(metavar="<action>")
    s = ds.add_parser("demo", help="generate a synthetic tomato/pepper dataset to test the pipeline")
    s.add_argument("--name", default="demo")
    s.add_argument("--count", type=int, default=200, help="number of images")
    s.add_argument("--size", type=int, default=640, help="image size in pixels")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_dataset_demo, overrides=False)

    s = ds.add_parser("split", help="build datasets/<name> from a folder of labeled images")
    s.add_argument("source", help="folder with images and YOLO .txt labels (side by side, or images/ + labels/)")
    s.add_argument("--name", required=True, help="dataset name (folder under datasets/)")
    s.add_argument("--classes", nargs="+", action=_ClassNames,
                   help="class names in id order (default: read classes.txt)")
    s.add_argument("--val", type=float, default=0.2, help="fraction for validation (default 0.2)")
    s.add_argument("--test", type=float, default=0.0, help="fraction for a held-out test set (default 0)")
    s.add_argument("--seed", type=int, default=0, help="shuffle seed")
    s.add_argument("--move", action="store_true", help="move files instead of copying")
    s.add_argument("--overwrite", action="store_true", help="replace an existing dataset with the same name")
    s.set_defaults(func=cmd_dataset_split, overrides=False)

    s = ds.add_parser("check", help="validate a dataset's folders and label files")
    s.add_argument("data", help="data.yaml path or dataset name")
    s.set_defaults(func=cmd_dataset_check, overrides=False)

    s = sub.add_parser("label", help="label images with X-AnyLabeling (offline), optionally pre-labeled by a model")
    s.add_argument("folder", help="folder of images to label; labels are saved next to the images")
    s.add_argument("--classes", nargs="+", action=_ClassNames,
                   help="class names in id order (default: the folder's classes.txt)")
    s.add_argument("--model", help="pre-label unlabeled images with this model (run folder, .pt, bundled name)")
    s.add_argument("--conf", type=float, default=0.25, help="minimum confidence for pre-labels (default 0.25)")
    s.add_argument("--imgsz", type=int, help="pre-labeling image size (default: the model's training size)")
    s.add_argument("--device", help="pre-labeling device (default: GPU if available)")
    s.add_argument("--overwrite", action="store_true", help="pre-label images that already have labels too")
    s.add_argument("--no-assist", action="store_true", help="do not prepare the model for the in-app AI assist")
    s.add_argument("--convert-only", action="store_true",
                   help="do not open the app; only convert the app's .json files to YOLO .txt labels")
    s.set_defaults(func=cmd_label, overrides=False)

    s = sub.add_parser("train", help="train a model on your dataset")
    s.add_argument("--data", help="data.yaml path or dataset name under datasets/")
    s.add_argument("--model", help="starting weights (default yolo26n.pt) or a model YAML to train from scratch")
    s.add_argument("--config", default="train.yaml", help="training config (default configs/train.yaml)")
    s.add_argument("--cpu-config", default="train_cpu.yaml",
                   help="extra settings applied when training on the CPU (default configs/train_cpu.yaml; none = off)")
    s.add_argument("--epochs", type=int)
    s.add_argument("--imgsz", type=int, help="training image size")
    s.add_argument("--batch", type=_batch, help="batch size; -1 = auto for GPU memory, 0.7 = use 70%% of GPU memory")
    s.add_argument("--device", help="0, 0,1, cpu (default: GPU if available)")
    s.add_argument("--workers", type=int, help="data loader processes")
    s.add_argument("--patience", type=int, help="stop after N epochs without improvement")
    s.add_argument("--name", help="run name (folder under runs/train/)")
    s.add_argument("--resume", metavar="RUN", help="resume an interrupted run (run folder or last.pt)")
    s.set_defaults(func=cmd_train, overrides=True)

    s = sub.add_parser("val", help="measure accuracy on the validation or test split")
    s.add_argument("--model", required=True, help="run folder, .pt file, or exported model")
    s.add_argument("--data", help="data.yaml (default: the dataset the model was trained on)")
    s.add_argument("--split", default="val", choices=["train", "val", "test"])
    s.add_argument("--imgsz", type=int)
    s.add_argument("--batch", type=int)
    s.add_argument("--conf", type=float, help="confidence threshold (default 0.001 for mAP)")
    s.add_argument("--iou", type=float, help="NMS IoU threshold")
    s.add_argument("--device")
    s.add_argument("--name")
    s.set_defaults(func=cmd_val, overrides=True)

    s = sub.add_parser("predict", help="detect objects in images, folders, videos or cameras")
    s.add_argument("--model", required=True, help="run folder, .pt file, or exported model folder/file")
    s.add_argument("--source", required=True, help="image, folder, glob, video, camera index (0), RTSP URL, or picam")
    s.add_argument("--conf", type=float, help="minimum confidence (default 0.25)")
    s.add_argument("--iou", type=float, help="NMS IoU threshold (default 0.7)")
    s.add_argument("--imgsz", type=int)
    s.add_argument("--device")
    s.add_argument("--max-det", type=int, dest="max_det")
    s.add_argument("--classes", nargs="+", action=_ClassNames, help="only these classes (names or ids)")
    s.add_argument("--show", action="store_true", help="display results in a window")
    s.add_argument("--no-save", action="store_true", help="do not save annotated images/videos")
    s.add_argument("--save-txt", action="store_true", help="save YOLO-format .txt results")
    s.add_argument("--save-crop", action="store_true", help="save a cropped image of every detection")
    s.add_argument("--track", action="store_true", help="track objects across video frames (gives IDs)")
    s.add_argument("--cam-width", type=int, default=1280, help="picam capture width")
    s.add_argument("--cam-height", type=int, default=720, help="picam capture height")
    s.add_argument("--name")
    s.set_defaults(func=cmd_predict, overrides=True)

    s = sub.add_parser("export", help="convert a trained model for deployment (NCNN for Raspberry Pi)")
    s.add_argument("--model", required=True, help="run folder or .pt file")
    s.add_argument("--format", default="ncnn", help="ncnn (default), onnx, torchscript, openvino, engine, ...")
    s.add_argument("--imgsz", type=int, help="input size (default: the training size)")
    s.add_argument("--half", action="store_true", help="FP16 weights (smaller, usually as accurate)")
    s.add_argument("--int8", action="store_true", help="INT8 quantization (formats that support it)")
    s.add_argument("--batch", type=int)
    s.add_argument("--device", help="export device (default cpu)")
    s.set_defaults(func=cmd_export, overrides=True)
    return p


def main(argv: list[str] | None = None) -> int:
    env.configure()
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    if extra and not args.overrides:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    return args.func(args, extra) or 0
