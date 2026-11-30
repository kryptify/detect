# detect — Manual

Offline custom object detection with Ultralytics YOLO26: configure, train, validate, run and deploy.

Contents

1. [How the project works](#1-how-the-project-works)
2. [Requirements](#2-requirements)
3. [Folder layout](#3-folder-layout)
4. [Prepare the offline bundle (online PC)](#4-prepare-the-offline-bundle-online-pc)
5. [Set up on an offline Windows PC](#5-set-up-on-an-offline-windows-pc)
6. [Set up on a Raspberry Pi 5](#6-set-up-on-a-raspberry-pi-5)
7. [Check the installation](#7-check-the-installation)
8. [Build a dataset](#8-build-a-dataset)
9. [Train](#9-train)
10. [Validate](#10-validate)
11. [Predict (inference)](#11-predict-inference)
12. [Export and deploy to the Raspberry Pi](#12-export-and-deploy-to-the-raspberry-pi)
13. [Use the standard `yolo` command](#13-use-the-standard-yolo-command)
14. [Use the model from your own Python code](#14-use-the-model-from-your-own-python-code)
15. [Licensing](#15-licensing)
16. [Updating versions and adding platforms](#16-updating-versions-and-adding-platforms)
17. [Troubleshooting](#17-troubleshooting)
18. [Command reference](#18-command-reference)

Commands are shown for Windows as `.\detect ...` (works in PowerShell and cmd). On the Raspberry Pi
use `./detect.sh ...` with the same arguments, and `/` instead of `\` in paths.

---

## 1. How the project works

- **Online once, offline forever.** `scripts/prepare_offline.ps1` downloads every Python package
  (as wheel files), the YOLO26 pretrained weights, the fonts used to draw labels and a Python installer into
  the project folder. After that, setup and all commands work with no network connection.
- **Exact versions.** Package versions are resolved once and written to `requirements/lock/<target>.txt`.
  The offline install uses only those files (`pip install --no-index`), so every machine gets identical
  versions.
- **Nothing leaves the folder.** The `detect` command sets Ultralytics' config directory to
  `vendor/Ultralytics/`, its weights folder to `weights/`, datasets to `datasets/` and outputs to `runs/`.
  It also sets `YOLO_OFFLINE=true` (no network checks or downloads) and `YOLO_AUTOINSTALL=false` (no
  automatic `pip install`).
- **One command, plain YOLO underneath.** `detect` is a thin wrapper around the Ultralytics Python API with
  friendlier defaults and dataset tools. Any Ultralytics argument can be added as `key=value`.

Bundled targets (built by default):

| Target folder | Machine | PyTorch build | Size |
|---|---|---|---|
| `win-cu130-py310` | Windows 10/11 x64, Python 3.10 | CUDA 13.0 (falls back to CPU if no NVIDIA GPU) | 2.0 GB |
| `pi-aarch64-py313` | Raspberry Pi 5 (or 4), 64-bit Raspberry Pi OS Trixie | CPU | 0.3 GB |

With the five pretrained weights, fonts and the Python installer, the whole bundle is about 2.6 GB.

## 2. Requirements

**Windows training PC**

- Windows 10 or 11, 64-bit.
- Python 3.10 (the version used to build the bundle). The installer is included in `vendor/python/`.
- For GPU training: an NVIDIA GPU and its **driver** installed. The driver is not part of the bundle because
  it depends on the GPU model; download it from nvidia.com on any online PC and copy it over.
  - `cu130` bundle (default): GTX 16 / RTX 20-series or newer, driver 580 or newer.
  - `cu126` bundle: also older GPUs such as GTX 10-series, works with older drivers.
  - No NVIDIA GPU: everything still works on the CPU, only training is much slower.
- Disk: about 6 GB for the project with the bundle, plus your datasets.

**Raspberry Pi**

- Raspberry Pi 5 (recommended) or 4, **64-bit** Raspberry Pi OS.
- Python version must match the bundle: Trixie = 3.13 (default bundle), Bookworm = 3.11
  (build with `-PiPython 3.11`). Check with `python3 --version`.
- Camera Module (Picamera2, preinstalled on Raspberry Pi OS) or a USB webcam.
- The Pi is for running detection. Training on a Pi is possible but extremely slow.

## 3. Folder layout

```text
detect/
├── detect.cmd / detect.sh      launchers for the detect command (Windows / Pi)
├── yolo.cmd / yolo.sh          launchers for the standard Ultralytics yolo command, kept offline
├── detect/                     Python package (CLI, dataset tools, camera loop)
├── configs/train.yaml          default training settings
├── datasets/<name>/            your datasets: data.yaml, images/{train,val,test}, labels/{train,val,test}
├── weights/                    YOLO26 pretrained weights (yolo26n/s/m/l/x.pt)
├── runs/
│   ├── train/<name>/           training runs: weights/best.pt, last.pt, plots, results.csv
│   ├── val/<name>/             validation plots
│   └── predict/<name>/         annotated images and videos
├── requirements/
│   ├── common.in, export.in    what to install (edit these to add packages)
│   └── lock/<target>.txt       exact resolved versions per platform
├── scripts/
│   ├── prepare_offline.ps1     ONLINE: download the bundle
│   ├── setup_windows.ps1       OFFLINE: create .venv on Windows
│   └── setup_pi.sh             OFFLINE: create .venv on the Pi
├── vendor/
│   ├── wheels/<target>/        all Python packages as wheel files
│   ├── Ultralytics/            fonts + Ultralytics settings.json
│   └── python/                 Python installer for offline Windows PCs
└── .venv/                      the Python environment (created by setup, one per machine)
```

`.venv` is machine-specific. When you copy the project to another machine, delete or ignore `.venv` and run
the setup script there.

## 4. Prepare the offline bundle (online PC)

Run on a Windows PC with internet and Python 3.10 installed:

```powershell
cd D:\PH\Projects\detect
powershell -ExecutionPolicy Bypass -File scripts\prepare_offline.ps1
```

What it does:

1. Creates a temporary tool environment in `.prep/` with `pip` and `uv`.
2. Resolves exact versions for each target and writes `requirements/lock/<target>.txt`.
3. Downloads all wheels into `vendor/wheels/<target>/` (the Windows CUDA bundle is about 2 GB).
4. Downloads `yolo26n/s/m/l/x.pt` into `weights/` and `Arial.ttf`, `Arial.Unicode.ttf` into
   `vendor/Ultralytics/`.
5. Downloads the Python 3.10 installer into `vendor/python/`.
6. Creates `.venv` on this PC from the downloaded wheels with `--no-index`, which proves the bundle is
   complete, then runs `detect check`.

Options:

| Option | Default | Meaning |
|---|---|---|
| `-Targets windows,pi` | both | which bundles to build |
| `-Cuda cu130\|cu126\|cpu` | `cu130` | Windows PyTorch build (see section 2). `cpu` is much smaller (well under 1 GB) |
| `-PiPython 3.13\|3.11\|3.12` | `3.13` | Python version on the Pi |
| `-Weights yolo26n,yolo26s` | all five | pretrained weights to include |
| `-Python <path>` | `python` | Python used for the Windows bundle (its version is what offline PCs need) |
| `-NoVenv` | off | skip creating `.venv` on this PC |

Examples:

```powershell
# Older GPU, Raspberry Pi OS Bookworm, only the small models:
powershell -ExecutionPolicy Bypass -File scripts\prepare_offline.ps1 -Cuda cu126 -PiPython 3.11 -Weights yolo26n,yolo26s

# Rebuild only the Pi bundle:
powershell -ExecutionPolicy Bypass -File scripts\prepare_offline.ps1 -Targets pi
```

The script is safe to re-run: files that already exist are skipped.

**Copying the project.** Copy the whole `detect` folder (USB drive, network share). You can leave out
`.venv/`, `.prep/` and `runs/`. To save space on the Pi, you can also leave out the Windows wheel folder
and the Python installer, and vice versa.

## 5. Set up on an offline Windows PC

1. If Python 3.10 is not installed, run the installer in `vendor\python\` and tick
   **"Add python.exe to PATH"**.
2. For GPU training, install the NVIDIA driver (see section 2).
3. Open PowerShell in the project folder and run:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
   ```

   Options: `-Python C:\path\to\python.exe` to use a specific Python, `-Recreate` to rebuild `.venv`.

The script checks the Python version, creates `.venv`, installs every package from
`vendor\wheels\<target>` with no network access and runs `.\detect check`.

## 6. Set up on a Raspberry Pi 5

1. Install **64-bit** Raspberry Pi OS (Desktop recommended; see Troubleshooting for Lite).
2. Copy the project folder to the Pi, for example to `~/detect`.
3. Run:

   ```bash
   cd ~/detect
   bash scripts/setup_pi.sh
   chmod +x detect.sh yolo.sh
   ```

The `.venv` is created with access to system packages so the Raspberry Pi camera library (Picamera2) can be
used. `--recreate` rebuilds it.

## 7. Check the installation

```powershell
.\detect check           # versions, device (GPU/CPU), weights, fonts, offline flags
.\detect check --smoke   # also runs yolo26n on a sample image
```

Example output (a PC without an NVIDIA GPU):

```text
python       3.10.6 (AMD64)
torch        2.14.1+cu130 (CUDA 13.0)
device       CPU, 20 threads (CUDA build, but no NVIDIA GPU or driver found)
ultralytics  8.4.223
opencv       5.1.0.95
ncnn         1.0.20261020
onnx         1.23.2
onnxruntime  1.23.2
pnnx         20260526
lap          0.5.14
offline      YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
weights      yolo26l.pt (53 MB), yolo26m.pt (44 MB), yolo26n.pt (6 MB), yolo26s.pt (20 MB), yolo26x.pt (119 MB)
fonts        Arial.ttf, Arial.Unicode.ttf

Smoke test: yolo26n.pt on bus.jpg -> {'bus': 1, 'person': 4} in 7.1s
```

With a working NVIDIA GPU, `device` shows `GPU: NVIDIA ...`. If it says
`CPU ... (CUDA build, but no NVIDIA GPU or driver found)` on a GPU PC, the driver is missing or the GPU is not
supported by the bundle's CUDA version.

**Test the whole pipeline without your own data:**

```powershell
.\detect dataset demo                                 # synthetic red circles (tomato) and green ellipses (pepper)
.\detect train --data demo --epochs 10 --imgsz 320    # about a minute on a modern CPU
.\detect predict --model runs\train\demo-yolo26n --source datasets\demo\images\test
```

## 8. Build a dataset

### 8.1 Decide the classes

Each class is one thing the model outputs. For ripeness detection, make ripeness part of the class:

```text
0 tomato_ripe
1 tomato_unripe
2 pepper_ripe
3 pepper_unripe
```

Keep classes visually distinct and consistent. If you cannot tell two classes apart from the photo,
neither can the model. Add a class only if you need it in the output.

### 8.2 Collect images

- Use the same camera, distance, angle and lighting as the final device. Images from the real setup
  matter more than anything else.
- Aim for **at least 100–200 images and several hundred labeled objects per class** to start; 1,000+ objects
  per class gives robust models.
- Include hard cases: partly hidden fruit, leaves in front, backlight, shadows, different times of day,
  different plants.
- Include 5–10% **background images** with no target objects (empty plants, soil). They reduce false
  detections; just leave them without a label file.
- Avoid near-duplicate frames from video; pick every Nth frame.

### 8.3 Label

Draw one box around every visible object of every class, in every image. Unlabeled objects teach the model
that they are background. Boxes should fit tightly around the visible part.

Labeling tools that export the YOLO format and work offline:

| Tool | Notes |
|---|---|
| **X-AnyLabeling** | desktop app (Windows/Linux), standalone .exe available, can pre-label with a YOLO model |
| **Label Studio** | runs locally in a browser (`pip install label-studio` on a machine with internet first) |
| **CVAT** | self-hosted with Docker, good for teams |

Export as **YOLO** (sometimes "YOLO 1.1" or "Ultralytics YOLO"). You get images, one `.txt` per image and
usually a `classes.txt`.

### 8.4 YOLO label format

One `.txt` file per image, same file name, one line per object:

```text
<class_id> <x_center> <y_center> <width> <height>
```

All four coordinates are **normalized to 0–1** by the image width and height. Example for a 640×480 image
with a box from (100, 120) to (300, 360):

```text
0 0.312500 0.500000 0.312500 0.500000
```

x_center = (100+300)/2/640, y_center = (120+360)/2/480, width = 200/640, height = 240/480.

### 8.5 Create the dataset folder

Put the exported images and labels in one folder, either side by side or as `images/` + `labels/`:

```text
D:\labeled\tomato\                 D:\labeled\tomato\
├── classes.txt                     ├── classes.txt
├── img001.jpg          or          ├── images\img001.jpg ...
├── img001.txt                      └── labels\img001.txt ...
└── ...
```

Then:

```powershell
.\detect dataset split D:\labeled\tomato --name tomato --val 0.2 --test 0.1
```

This copies the files into `datasets\tomato\` with a random 70/20/10 split, writes `data.yaml` and checks
every label. Options:

| Option | Meaning |
|---|---|
| `--name` | dataset name, becomes `datasets\<name>\` |
| `--classes a b c` | class names in id order (default: read `classes.txt`) |
| `--val 0.2` | fraction of images for validation |
| `--test 0.1` | fraction for a held-out test set (default 0). Recommended once you have 500+ images |
| `--seed 0` | shuffle seed; same seed = same split |
| `--move` | move instead of copy |
| `--overwrite` | replace an existing dataset |

Resulting structure and `data.yaml`:

```text
datasets\tomato\
├── data.yaml
├── images\train\  images\val\  images\test\
└── labels\train\  labels\val\  labels\test\
```

```yaml
train: images/train
val: images/val
test: images/test
names:
  0: tomato_ripe
  1: tomato_unripe
```

Image and label folders are found relative to `data.yaml`, so the dataset keeps working when the project
is moved. You can also write `data.yaml` by hand, or use a dataset exported from Roboflow or similar
already in YOLO format (keep its `data.yaml`; remove any `path:` line or make it correct).

### 8.6 Check a dataset

```powershell
.\detect dataset check tomato
```

Reports images and boxes per split and class, images without objects, and errors such as class ids out of
range, coordinates not normalized, or malformed lines. Fix every error before training.

## 9. Train

### 9.1 Choose a model size

| Weights | Relative speed | Relative accuracy | Good for |
|---|---|---|---|
| `yolo26n.pt` | fastest | lowest | Raspberry Pi real time, quick experiments |
| `yolo26s.pt` | fast | good | Raspberry Pi (with lower FPS), most projects |
| `yolo26m.pt` | medium | better | PC/GPU deployment |
| `yolo26l.pt` | slow | high | PC/GPU deployment |
| `yolo26x.pt` | slowest | highest | maximum accuracy on a strong GPU |

Start from pretrained weights (transfer learning). This needs far less data than training from scratch.
For a Raspberry Pi target, train `n` and `s` and compare.

### 9.2 Start training

```powershell
.\detect train --data tomato --model yolo26s.pt
```

Defaults come from `configs\train.yaml`. Override them in three ways (later wins):

```powershell
# 1. edit configs\train.yaml, or use another file:
.\detect train --data tomato --config configs\my_train.yaml

# 2. common options:
.\detect train --data tomato --model yolo26n.pt --epochs 150 --imgsz 640 --batch 32 --device 0

# 3. any Ultralytics training argument as key=value:
.\detect train --data tomato optimizer=AdamW lr0=0.002 hsv_h=0.005 flipud=0.5 cache=ram
```

The run is saved to `runs\train\<dataset>-<model>\` (for example `runs\train\tomato-yolo26s`); a number is
appended if the folder exists. Use `--name` to choose the name.

### 9.3 Important training options

| Option | Default | Notes |
|---|---|---|
| `epochs` | 100 | passes over the training set. 100–300 is typical |
| `patience` | 30 | stop early when val mAP has not improved for this many epochs |
| `imgsz` | 640 | training size. Larger helps small objects but is slower. Deploy at the same size |
| `batch` | 16 | images per step. `-1` auto-fits GPU memory; `0.7` uses 70% of GPU memory. Lower it on "out of memory" |
| `device` | auto | `0` first GPU, `0,1` two GPUs, `cpu` |
| `workers` | 4 | data-loading processes. Use `0` if Windows shows multiprocessing errors |
| `cache` | false | `ram` caches images in memory (faster epochs if you have RAM), `disk` caches to files |
| `optimizer` | auto | `auto` chooses AdamW or MuSGD and the learning rate. `SGD`/`AdamW`/`MuSGD` to use `lr0` |
| `lr0` | 0.01 | initial learning rate (only when `optimizer` is not `auto`) |
| `amp` | true | mixed precision on GPU |
| `freeze` | none | freeze the first N layers, e.g. `freeze=10`, useful for very small datasets |
| `hsv_h`, `hsv_s`, `hsv_v` | 0.015, 0.7, 0.4 | color augmentation. Keep `hsv_h` small for ripeness (color) tasks |
| `degrees`, `translate`, `scale` | 0, 0.1, 0.5 | geometric augmentation |
| `fliplr`, `flipud` | 0.5, 0 | flip probabilities. `flipud=0.5` for top-down views |
| `mosaic`, `close_mosaic` | 1.0, 10 | 4-image mosaic, turned off for the last N epochs |
| `mixup` | 0 | blend images, sometimes helps large datasets |
| `save_period` | -1 | also save a checkpoint every N epochs |
| `rect` | false | rectangular batches (less padding) |
| `single_cls` | false | treat all classes as one |
| `fraction` | 1.0 | train on a fraction of the dataset (quick tests) |

The full list is in the Ultralytics documentation under "Train settings"; all of them work as `key=value`.

### 9.4 GPU or CPU

With the CUDA bundle and a working driver, training uses the GPU automatically. Watch the first lines of
output: `CUDA:0 (NVIDIA ...)` means GPU, `CPU` means CPU. Force with `--device 0` or `--device cpu`.

On CPU, use a small model and image size while experimenting:
`.\detect train --data tomato --model yolo26n.pt --imgsz 320 --epochs 30`.

### 9.5 Interrupt and resume

Press Ctrl+C to stop. Continue later from the last checkpoint with the same settings:

```powershell
.\detect train --resume runs\train\tomato-yolo26s
```

### 9.6 Continue training from your own model

To fine-tune a trained model on more data (a new run, not a resume):

```powershell
.\detect train --data tomato_v2 --model runs\train\tomato-yolo26s\weights\best.pt --epochs 50
```

### 9.7 Training outputs

Inside `runs\train\<name>\`:

| File | Meaning |
|---|---|
| `weights\best.pt` | the model with the best validation mAP. **Use this one** |
| `weights\last.pt` | the latest epoch, for resuming |
| `args.yaml` | every setting used |
| `results.csv`, `results.png` | losses and metrics per epoch |
| `confusion_matrix*.png` | which classes are confused with each other or with background |
| `Box*_curve.png` | precision, recall, F1 and precision-recall curves |
| `labels.jpg` | class counts and box size/position distribution |
| `train_batch*.jpg` | augmented training images with labels (check that labels look right) |
| `val_batch*_labels.jpg` / `val_batch*_pred.jpg` | validation ground truth vs predictions |

How to read `results.png`: training and validation losses should go down; mAP should go up and level off.
If validation loss rises while training loss keeps falling, the model is overfitting: add data, add
augmentation, or use a smaller model or fewer epochs (patience handles this automatically).

## 10. Validate

```powershell
.\detect val --model runs\train\tomato-yolo26s                 # validation split
.\detect val --model runs\train\tomato-yolo26s --split test    # held-out test split
```

`--model` accepts a run folder (uses `weights\best.pt`), a `.pt` file, or an exported model. `--data`
defaults to the dataset used for training. Plots are saved to `runs\val\<name>\`.

Metrics:

| Metric | Meaning |
|---|---|
| precision (P) | of the boxes the model drew, the fraction that were correct |
| recall (R) | of the real objects, the fraction the model found |
| mAP50 | mean average precision with a box counted correct at IoU ≥ 0.5 (overlap with the true box). Main "does it find things" number |
| mAP50-95 | mAP averaged over IoU 0.5 to 0.95. Also rewards tight, accurate boxes |

Rough guide for a custom dataset: mAP50 above 0.8 is good, above 0.9 is very good. Per-class numbers show
which class needs more or better data.

Use the **test** split for the final, honest number: it is never used to choose the best epoch.

**Improving a model,** in order of usual impact: fix label mistakes (check `val_batch*_pred.jpg` and the
confusion matrix), add images of the failure cases, balance the classes, train longer or with a larger
model, increase `imgsz` for small objects.

## 11. Predict (inference)

```powershell
.\detect predict --model runs\train\tomato-yolo26s --source D:\photos\img.jpg
.\detect predict --model runs\train\tomato-yolo26s --source D:\photos            # folder
.\detect predict --model runs\train\tomato-yolo26s --source "D:\photos\*.jpg"    # glob
.\detect predict --model runs\train\tomato-yolo26s --source D:\video.mp4         # video
.\detect predict --model runs\train\tomato-yolo26s --source 0 --show             # webcam 0, live window
.\detect predict --model runs\train\tomato-yolo26s --source rtsp://user:pass@192.168.1.10/stream
```

On the Pi with the Camera Module:

```bash
./detect.sh predict --model weights/tomato_ncnn_model --source picam --show
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--conf` | 0.25 | minimum confidence. Raise (0.4–0.6) for fewer false detections |
| `--iou` | 0.7 | overlap threshold for removing duplicate boxes |
| `--imgsz` | model's | inference size |
| `--classes tomato_ripe 2` | all | only these classes (names or ids) |
| `--max-det` | 300 | maximum boxes per image |
| `--show` | off | display a window (needs a desktop) |
| `--no-save` | off | do not save annotated images or videos |
| `--save-txt` | off | save detections as YOLO `.txt` files (add `save_conf=true` for confidences) |
| `--save-crop` | off | save a cropped image of every detection, per class |
| `--track` | off | track objects across video frames and assign IDs (for counting) |
| `--device` | auto | `0`, `cpu` |
| `--cam-width/--cam-height` | 1280×720 | Pi camera capture size |
| `--name` | model name | output folder under `runs\predict\` |

Extra Ultralytics prediction arguments work as `key=value`, for example `line_width=2`, `show_labels=false`,
`vid_stride=5` (every 5th video frame), `half=true` (FP16 on GPU).

Outputs go to `runs\predict\<name>\`: annotated images/videos, `labels\*.txt` with `--save-txt`
(`class x_center y_center width height [conf]`, normalized), and `crops\<class>\` with `--save-crop`.
The command also prints a summary of detections per class.

## 12. Export and deploy to the Raspberry Pi

PyTorch `.pt` models run on the Pi, but the **NCNN** format is several times faster on its CPU.

**1. Export on the Windows PC:**

```powershell
.\detect export --model runs\train\tomato-yolo26n --format ncnn
```

This creates `runs\train\tomato-yolo26n\weights\best_ncnn_model\` (a folder with `model.ncnn.param`,
`model.ncnn.bin` and `metadata.yaml`).

Options: `--imgsz 320` (smaller input, much faster, less accurate on small objects), `--half` (FP16).
Other formats: `onnx`, `openvino`, `torchscript`, `engine` (TensorRT, needs extra packages).

**2. Copy the folder to the Pi,** for example into `~/detect/weights/` and give it a clear name such as
`tomato_ncnn_model`.

**3. Run on the Pi:**

```bash
./detect.sh predict --model weights/tomato_ncnn_model --source picam --show     # Camera Module
./detect.sh predict --model weights/tomato_ncnn_model --source 0                # USB webcam
./detect.sh predict --model weights/tomato_ncnn_model --source ~/photos --conf 0.4
./detect.sh val --model weights/tomato_ncnn_model --data tomato                 # accuracy after export
```

**Speed tips on the Pi:** use `yolo26n`, export with `--imgsz 320` or `416`, use active cooling, and keep
the official 27 W power supply (the Pi slows down when undervolted or hot). The live camera loop prints FPS
every 10 frames.

## 13. Use the standard `yolo` command

`yolo.cmd` / `yolo.sh` run the normal Ultralytics CLI with the same offline settings:

```powershell
.\yolo predict model=runs\train\tomato-yolo26s\weights\best.pt source=D:\photos conf=0.4
.\yolo train data=datasets\tomato\data.yaml model=yolo26s.pt epochs=100 imgsz=640
.\yolo settings
```

Outputs then go to `runs\detect\...` (Ultralytics' default layout).

## 14. Use the model from your own Python code

Run your script with the project's Python (`.venv\Scripts\python.exe`, or `.venv/bin/python` on the Pi)
and call `configure()` before importing Ultralytics:

```python
from detect.env import configure

configure()  # offline mode + project folders; must come before importing ultralytics

from ultralytics import YOLO

model = YOLO("runs/train/tomato-yolo26s/weights/best.pt")  # or an exported *_ncnn_model folder

for result in model.predict("photo.jpg", conf=0.4, verbose=False):
    for box in result.boxes:
        name = result.names[int(box.cls)]
        confidence = float(box.conf)
        x1, y1, x2, y2 = box.xyxy[0].tolist()  # pixels
        print(f"{name} {confidence:.2f} at ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")
    annotated = result.plot()  # numpy BGR image with boxes drawn
```

For a camera loop, pass numpy frames (BGR, as from OpenCV) to `model.predict(frame)`. See
`detect/camera.py` for a Picamera2 example.

If your script lives outside the project folder, add the project folder to `PYTHONPATH` or
`sys.path` so `detect.env` can be imported.

## 15. Licensing

Ultralytics YOLO (code and pretrained weights, and by Ultralytics' terms models trained with it) is
licensed under **AGPL-3.0**:

- Free for personal use, research, learning and internal use.
- If you distribute software or a device that contains it, or offer it as a network service, you must
  release your complete source code under AGPL-3.0, or buy an **Ultralytics Enterprise License**.

The rest of this project's dependencies use permissive licenses (BSD, MIT, Apache 2.0).

## 16. Updating versions and adding platforms

Versions are pinned in two places:

- `requirements/common.in` and `requirements/export.in`: package list (Ultralytics version, export tools).
- `scripts/prepare_offline.ps1`: `$TorchVersion`, `$TorchvisionVersion` and the weights release URL.

To update: edit them, delete `vendor/wheels/` and `requirements/lock/`, re-run the prepare script online,
then re-run the setup script on each machine (`-Recreate` / `--recreate` for a clean environment).

Python 3.10 reached end of life in October 2026. To move the Windows bundle to Python 3.12, install it on
the online PC and run the prepare script with `-Python C:\path\to\python312\python.exe`; offline PCs then
need Python 3.12 (the installer is bundled automatically).

To add packages (for example `tensorboard`), add them to `requirements/common.in` (all targets) or
`export.in` (Windows only) and re-run the prepare script.

## 17. Troubleshooting

| Problem | Fix |
|---|---|
| `Model 'xyz' not found ... cannot be downloaded` | Use a bundled name (`yolo26n.pt` ...), a run folder, or a file path. To get other weights, prepare them online with `-Weights` |
| `The bundle was built for Python X but ... is Python Y` | Install the matching Python (`vendor\python\`) or rebuild the bundle for your version |
| `device` shows CPU on a GPU PC | Install/update the NVIDIA driver (580+ for `cu130`). For older GPUs rebuild with `-Cuda cu126` |
| `CUDA out of memory` | Lower `--batch` (8, 4) or `--imgsz`, or use `--batch -1` |
| Windows: `BrokenPipeError` / `DataLoader worker exited` | `workers=0`, or lower `workers` |
| Training is very slow on CPU | Expected. Use `yolo26n`, `--imgsz 320`, fewer epochs, or a GPU PC |
| mAP stays near 0 | Check labels: run `dataset check`, open `train_batch0.jpg` to see if boxes are on the objects. Wrong class order in `classes.txt` is a common cause |
| Many false detections | Raise `--conf`, add background images and hard negatives to the training set |
| Pi: `ImportError: libGL.so.1` | Use Raspberry Pi OS Desktop, or install the `libgl1` package (download the `.deb` online, `sudo apt install ./libgl1*.deb`) |
| Pi: Picamera2 crashes with a numpy error | System Picamera2 and the venv's numpy disagree. On Bookworm, rebuild the Pi bundle with `numpy<2` added to `common.in`, or use a USB webcam (`--source 0`) |
| Pi: `--show` fails | No desktop session. Run without `--show` (results are saved), or from the Pi desktop / VNC |
| PowerShell: "running scripts is disabled" | Use `powershell -ExecutionPolicy Bypass -File ...` as shown, and `.\detect` (a `.cmd` file, not affected) |
| `UserWarning: cudaGetDeviceCount() returned cudaErrorNotSupported` | Harmless on PCs without an NVIDIA GPU: the CUDA build of PyTorch is falling back to the CPU |
| `WARNING Ultralytics settings updated to the latest schema` | Shown once after setup or after moving the folder; the project paths are kept |
| Need internet features temporarily | Set `YOLO_OFFLINE=false` (PowerShell: `$env:YOLO_OFFLINE="false"`) before running |

## 18. Command reference

```text
detect check [--smoke]
detect dataset demo   [--name demo] [--count 200] [--size 640] [--seed 0]
detect dataset split  SOURCE --name NAME [--classes ...] [--val 0.2] [--test 0.0] [--seed 0] [--move] [--overwrite]
detect dataset check  DATA
detect train   [--data DATA] [--model yolo26n.pt] [--config train.yaml] [--epochs N] [--imgsz N] [--batch N]
               [--device D] [--workers N] [--patience N] [--name NAME] [--resume RUN] [key=value ...]
detect val     --model MODEL [--data DATA] [--split val|test|train] [--imgsz N] [--batch N] [--conf X] [--iou X]
               [--device D] [--name NAME] [key=value ...]
detect predict --model MODEL --source SOURCE [--conf X] [--iou X] [--imgsz N] [--classes ...] [--max-det N]
               [--show] [--no-save] [--save-txt] [--save-crop] [--track] [--device D]
               [--cam-width W] [--cam-height H] [--name NAME] [key=value ...]
detect export  --model MODEL [--format ncnn] [--imgsz N] [--half] [--int8] [--batch N] [--device cpu] [key=value ...]
```

`DATA` = dataset name under `datasets/` or a `data.yaml` path. `MODEL` = run folder, `.pt` file, bundled
weight name, or exported model. Run any command with `-h` for help.
