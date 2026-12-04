# detect — Manual

Offline custom object detection with Ultralytics YOLO26: configure, train, validate, run and deploy.

Contents

1. [How the project works](#1-how-the-project-works)
2. [Requirements](#2-requirements)
3. [Folder layout](#3-folder-layout)
4. [Copy the project to a machine](#4-copy-the-project-to-a-machine)
5. [Set up on a Windows PC](#5-set-up-on-a-windows-pc)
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
16. [Rebuilding the bundle (maintainers only)](#16-rebuilding-the-bundle-maintainers-only)
17. [Troubleshooting](#17-troubleshooting)
18. [Command reference](#18-command-reference)
19. [Further reading](#19-further-reading)

Commands are shown for Windows as `.\detect ...` (works in PowerShell and cmd). On the Raspberry Pi
use `./detect.sh ...` with the same arguments, and `/` instead of `\` in paths.

---

## 1. How the project works

- **Offline from the start.** The folder already contains a portable Python for Windows (with its own copy
  of the Microsoft Visual C++ runtime), every Python package as wheel files, the YOLO26 pretrained weights
  and the fonts used to draw labels. Setup and all
  commands work with no network connection, on a machine that has never been online, and nothing has to be
  installed first.
- **GPU or CPU.** Windows has two package bundles: NVIDIA CUDA and CPU-only. Setup picks the right one for the
  PC. Training, validation and prediction work on both; on the CPU, training automatically uses lighter
  settings (section 9.4).
- **Exact versions.** Package versions are fixed in `requirements/lock/<target>.txt`. Setup installs only
  those files (`pip install --no-index`), so every machine gets identical versions.
- **Nothing leaves the folder.** The `detect` command sets Ultralytics' config directory to
  `vendor/Ultralytics/`, its weights folder to `weights/`, datasets to `datasets/` and outputs to `runs/`.
  It also sets `YOLO_OFFLINE=true` (no network checks or downloads) and `YOLO_AUTOINSTALL=false` (no
  automatic `pip install`).
- **One command, plain YOLO underneath.** `detect` is a thin wrapper around the Ultralytics Python API with
  friendlier defaults and dataset tools. Any Ultralytics argument can be added as `key=value`.

Bundled targets:

| Target folder | Machine | PyTorch build | Size |
|---|---|---|---|
| `win-cu130-py310` | Windows 10/11 x64 with an NVIDIA GPU | CUDA 13.0 | 2.0 GB |
| `win-cpu-py310` | Windows 10/11 x64 without an NVIDIA GPU | CPU | 0.3 GB |
| `pi-aarch64-py313` | Raspberry Pi 5 (or 4), Raspberry Pi OS Trixie (Python 3.13) | CPU | 0.3 GB |
| `pi-aarch64-py311` | Raspberry Pi 5 (or 4), Raspberry Pi OS Bookworm (Python 3.11) | CPU | 0.3 GB |
| `win-label-py312` | Windows: the labeling app X-AnyLabeling (section 8.3) | — | 0.4 GB |

Plus `vendor/python/` (portable Python 3.10 for Windows, and 3.12 for the labeling app, 57 MB each) and the
five pretrained weights (0.23 GB). The whole bundle is about 3.7 GB.

## 2. Requirements

**Windows training PC**

- Windows 10 or 11, 64-bit. Nothing else: Python is bundled (portable, not installed).
- **CPU only:** works on any PC. Training is slower than on a GPU; a modern 8+ core CPU is fine for datasets
  of a few hundred to a few thousand images with the `n` and `s` models.
- **NVIDIA GPU (optional, much faster training):** GTX 16 / RTX 20-series or newer with **driver 580 or
  newer** installed. The driver is the one thing that is not bundled, because it depends on the GPU model; it
  usually comes with the PC or Windows Update. Without a working driver, setup still works and uses the CPU.
  Older GPUs (GTX 10-series) need a `cu126` bundle (section 16).
- **CUDA version.** PyTorch brings its own CUDA 13.0 libraries, so an installed CUDA Toolkit (12.4, 11.6, ...)
  is not used and does not matter. Only the driver matters: run `nvidia-smi` and look at `CUDA Version` in the
  top right. It must say **13.0 or higher**. If it says 12.4 or 11.6, the driver is too old: install a current
  driver (580+). Newer drivers still run programs built for older CUDA versions, so other CUDA software on
  the PC keeps working.
- Disk: about 3.7 GB for the project (1.7 GB without the CUDA bundle), plus `.venv` after setup (1.1 GB
  CPU, about 3.5 GB CUDA) and `.venv-label` for the labeling app (1.2 GB), plus your datasets and runs.

**Raspberry Pi**

- Raspberry Pi 5 (recommended) or 4, **64-bit** Raspberry Pi OS.
- Raspberry Pi OS Trixie (Python 3.13) or Bookworm (Python 3.11); both are bundled and setup picks the one
  that matches `python3 --version`. The Bookworm bundle uses numpy 1.26 and OpenCV 4.11 instead of numpy 2
  and OpenCV 5, because Bookworm's preinstalled Picamera2 only works with numpy 1.x.
- Camera Module (Picamera2, preinstalled on Raspberry Pi OS) or a USB webcam.
- The Pi is for running detection. Training on a Pi is possible but extremely slow.

## 3. Folder layout

```text
detect/
├── detect.cmd / detect.sh      launchers for the detect command (Windows / Pi)
├── yolo.cmd / yolo.sh          launchers for the standard Ultralytics yolo command, kept offline
├── detect/                     Python package (CLI, dataset tools, camera loop)
├── configs/train.yaml          default training settings
├── configs/train_cpu.yaml      extra settings applied when training on the CPU
├── datasets/<name>/            your datasets: data.yaml, images/{train,val,test}, labels/{train,val,test}
├── weights/                    YOLO26 pretrained weights (yolo26n/s/m/l/x.pt)
├── runs/
│   ├── train/<name>/           training runs: weights/best.pt, last.pt, plots, results.csv
│   ├── val/<name>/             validation plots
│   └── predict/<name>/         annotated images and videos
├── requirements/
│   ├── common.in, export.in    what to install (edit these to add packages)
│   ├── label.in                the labeling app (X-AnyLabeling)
│   └── lock/<target>.txt       exact resolved versions per platform
├── scripts/
│   ├── setup_windows.ps1       create .venv on Windows (offline)
│   ├── setup_pi.sh             create .venv on the Pi (offline)
│   └── prepare_offline.ps1     maintainers only, needs internet: rebuild/update the bundle
├── vendor/
│   ├── python/cpython-3.10.*/  portable Python for Windows
│   ├── python/cpython-3.12.*/  portable Python for the labeling app
│   ├── wheels/<target>/        all Python packages as wheel files
│   └── Ultralytics/            fonts + Ultralytics settings.json
├── .venv/                      the Python environment (created by setup, one per machine)
├── .venv-label/                Windows: the labeling app's environment (created by setup)
└── .labeler/                   Windows: the labeling app's settings
```

`.venv` and `.venv-label` are created by the setup script on each machine. They are tied to that machine
and folder location; if you move or copy the folder, run the setup script again (it notices and rebuilds
them by itself).

Everything above except `.venv/`, `.venv-label/`, `.labeler/`, `runs/`, your datasets and
`vendor/Ultralytics/settings.json` (rewritten on every run with this folder's paths) is stored in the git
repository. Wheels and `.pt` weights are stored
with Git LFS; the portable Python is stored as normal files so that it is always complete.

## 4. Copy the project to a machine

The folder is the complete, ready-to-use package. Copy it with a USB drive, network share or zip file. No
internet connection and no installed software are needed on the target machine.

What you can leave out when copying:

| Leave out | When |
|---|---|
| `.venv/`, `.venv-label/`, `.labeler/`, `.prep/`, `runs/` | always (created on demand, machine-specific, or old results) |
| `vendor/wheels/pi-*` | copying to a Windows PC |
| `vendor/wheels/win-*`, `vendor/python/` | copying to a Raspberry Pi |
| `vendor/wheels/win-cu130-*` | Windows PC without an NVIDIA GPU (saves 2 GB) |
| `vendor/wheels/win-cpu-*` | Windows PC with an NVIDIA GPU |
| `vendor/wheels/win-label-*`, `vendor/python/cpython-3.12.*` | Windows PC where nobody labels images (saves 0.4 GB) |
| unused `weights/yolo26*.pt` | to save space; keep the sizes you train with |

**Cloning instead of copying.** The repository contains the complete bundle (wheels and weights are stored
with Git LFS), so a clone is just as complete as a copy. The clone itself needs internet once; after that
everything is offline. Git LFS must be installed before cloning, otherwise the large files arrive as small
text pointers and the setup script stops with a message telling you to run `git lfs pull`.

```bash
git lfs install                                        # once per machine; Pi: sudo apt install git-lfs first
git clone https://github.com/kryptify/detect.git
```

A full clone downloads about 3.7 GB. GitHub's free plan includes a limited monthly Git LFS download
allowance (shown under GitHub **Settings → Billing**), so prefer copying the folder when setting up many
machines. To download only what one machine needs, skip the large files during the clone and fetch a
subset:

```bash
# Raspberry Pi OS Trixie, only the n and s weights (about 0.4 GB)
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/kryptify/detect.git
cd detect
git lfs pull --include "vendor/wheels/pi-aarch64-py313/*,weights/yolo26n.pt,weights/yolo26s.pt"
```

```powershell
# Windows PC without an NVIDIA GPU, with the labeling app (about 1.1 GB)
$env:GIT_LFS_SKIP_SMUDGE = "1"; git clone https://github.com/kryptify/detect.git; $env:GIT_LFS_SKIP_SMUDGE = $null
cd detect
git lfs pull --include "vendor/wheels/win-cpu-py310/*,vendor/wheels/win-label-py312/*,weights/*"
```

Files you skipped stay as small pointer files. Setup stops if the bundle it uses is incomplete, and warns
about weights and the labeling app if they were not downloaded; `detect check` lists them as `not downloaded`, and using one stops
with the exact `git lfs pull` command to fetch it. Fetch more later (with internet) with another
`git lfs pull --include ...`, or `git lfs pull` for everything.

To update an existing clone to a newer version of the project, run `git pull` (online), then the setup
script again.

## 5. Set up on a Windows PC

Open PowerShell in the project folder and run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

The script, with no network access:

1. Looks for an NVIDIA graphics card and picks the bundle: `win-cu130-*` if one is found, otherwise
   `win-cpu-*`.
2. Uses the bundled portable Python from `vendor\python\` (nothing is installed in Windows).
3. Creates `.venv` and installs every package from `vendor\wheels\<bundle>` with `--no-index`.
4. Creates `.venv-label` with the labeling app X-AnyLabeling from `vendor\wheels\win-label-*` and the
   bundled Python 3.12 (section 8.3). It has its own environment because it needs a newer Python and
   different package versions than training.
5. Runs `.\detect check`.

The first run takes a few minutes; later runs only check the environments and take seconds.

Options:

| Option | Meaning |
|---|---|
| `-Device cpu` | use the CPU bundle even if an NVIDIA GPU is present |
| `-Device cuda` | use the CUDA bundle even if no NVIDIA GPU was detected |
| `-Recreate` | delete and rebuild `.venv` and `.venv-label` |
| `-NoLabeler` | do not set up the labeling app |
| `-Python C:\path\python.exe` | use another Python 3.10 instead of the bundled one |

Running the script again is safe. It rebuilds `.venv` automatically when the bundle changes (for example
`-Device cpu` after a CUDA setup) or when `.venv` no longer works because the folder moved.

For GPU training, the NVIDIA driver must be installed (section 2). If you install a GPU or driver later,
run the setup script again; it switches to the CUDA bundle.

## 6. Set up on a Raspberry Pi 5

1. Install **64-bit** Raspberry Pi OS, Trixie or Bookworm (Desktop recommended; see Troubleshooting for
   Lite).
2. Copy the project folder to the Pi, for example to `~/detect`, or clone it there (section 4).
3. Run:

   ```bash
   cd ~/detect
   bash scripts/setup_pi.sh
   chmod +x detect.sh yolo.sh
   ```

The script uses the system `python3`, picks the matching bundle (`pi-aarch64-py313` or `pi-aarch64-py311`)
and installs it offline. The `.venv` has access to system packages so the Raspberry Pi camera library
(Picamera2) can be used. `--recreate` rebuilds it.

## 7. Check the installation

```powershell
.\detect check           # versions, device (GPU/CPU), weights, fonts, offline flags
.\detect check --smoke   # also runs yolo26n on a sample image
```

Example output (a PC without an NVIDIA GPU):

```text
python       3.10.22 (AMD64)
bundle       win-cpu-py310
torch        2.14.1+cpu (CPU-only build)
device       CPU, 20 threads
ultralytics  8.4.223
opencv       5.1.0.95
ncnn         1.0.20261020
onnx         1.23.2
onnxruntime  1.23.2
pnnx         20260526
lap          0.5.14
offline      YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
weights      yolo26l.pt (53 MB), yolo26m.pt (44 MB), yolo26n.pt (6 MB), yolo26s.pt (20 MB), yolo26x.pt (119 MB)
labeler      X-AnyLabeling 4.3.4 (.venv-label)
fonts        Arial.ttf, Arial.Unicode.ttf

Smoke test: yolo26n.pt on bus.jpg -> {'bus': 1, 'person': 4} in 7.1s
```

On a PC with a working NVIDIA GPU, `bundle` is `win-cu130-py310` and `device` shows `GPU: NVIDIA ...`. If it
says `CPU ... (CUDA build, but no NVIDIA GPU or driver found)`, the driver is missing or too old, or the GPU
is not supported by the bundle's CUDA version. Training then still works on the CPU.

**Test the whole pipeline without your own data:**

```powershell
.\detect dataset demo                                 # synthetic red circles (tomato) and green ellipses (pepper)
.\detect train --data demo --epochs 10                # about a minute on a modern CPU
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

The project includes the labeling app **X-AnyLabeling** (Windows only, installed offline by
`setup_windows.ps1` into its own environment `.venv-label`). Put the images in a folder and run:

```powershell
.\detect label D:\labeled\tomato --classes tomato_ripe tomato_unripe pepper_ripe pepper_unripe
```

This writes `classes.txt` into the folder, opens the app on the folder and allows only those class names.
Every image gets its labels saved automatically next to it as a `.json` file. When you close the window,
`detect label` converts them to YOLO `.txt` files (section 8.4), prints a summary and the next command
(section 8.5). Run the same command again to continue later: existing labels (`.json` or YOLO `.txt`) are
opened for editing, and `--classes` can be left out once `classes.txt` exists. To change the classes of a
folder that is already labeled, edit `classes.txt` by hand and only add new classes at the end; `detect
label` refuses a different `--classes` list because it would change the meaning of existing class ids.

Keys in X-AnyLabeling:

| Key | Action |
|---|---|
| `R` | draw a rectangle (click two corners) |
| `D` / `A` | next / previous image |
| `Delete` | delete the selected box |
| `Ctrl+E` | change the class of the selected box |
| `Ctrl+D` | duplicate the selected box |
| `Ctrl+Z` | undo |
| `Ctrl+F` | fit the image to the window |
| `Ctrl+A` | open the AI assist panel (see below) |

**Pre-labeling with a model.** Once you have any trained model, let it draw the boxes and only correct
them. This is much faster than drawing every box:

```powershell
.\detect label D:\labeled\tomato --model runs\train\tomato-yolo26n
```

Before the app opens, the model labels every image that has no labels yet; boxes for classes that are not
in `classes.txt` are dropped. Pre-labeled boxes show their confidence score. **Check every image**: move
or resize wrong boxes, delete false ones and add missed ones. A model trained on your first 100–200
labeled images is a good pre-labeler for the next batch; retrain with the larger set and repeat. The
bundled pretrained weights (`--model yolo26n`) know the 80 COCO classes (person, car, dog, apple,
orange, ...) and help only if your classes have those names.

The model is also added to the app's **AI assist** (the export to ONNX takes a few seconds the first time):
press `Ctrl+A`, pick the model name (for example `tomato-yolo26n`) in the model list, then press `I` to
label the current image or `Ctrl+B` for all images. It only proposes classes from `classes.txt`.

| Option | Meaning |
|---|---|
| `--classes a b c` | class names in id order (also `a,b,c`). Default: the folder's `classes.txt`, else the model's classes |
| `--model MODEL` | pre-label with a run folder, `.pt` file or bundled weight name |
| `--conf 0.25` | minimum confidence for pre-labels |
| `--imgsz N`, `--device D` | inference size and device for pre-labeling |
| `--overwrite` | pre-label all images again, replacing their labels |
| `--no-assist` | do not export the model for the in-app AI assist |
| `--convert-only` | do not open the app, only convert the `.json` labels to YOLO `.txt` |

Images you never open in the app get no label file, and `dataset split` treats them as background images
with no objects. The summary lists how many there are; label them or move them out of the folder first.

Other offline labeling tools work too (on the Raspberry Pi or Linux, for example):

| Tool | Notes |
|---|---|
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

### 9.4 Training on the CPU

Training works without a GPU. The `detect train` command decides the device like this:

- `--device` (or `device:` in the config) set: use it. `cpu` forces the CPU, `0` the first GPU.
- Not set: the first NVIDIA GPU if PyTorch can use one, otherwise the CPU.

When training runs on the CPU, `configs\train_cpu.yaml` is applied on top of `configs\train.yaml`:

| Setting | CPU value | Why |
|---|---|---|
| `imgsz` | 416 | about 2.4× less compute per image than 640; a good input size for the Raspberry Pi too |
| `batch` | 8 | lower memory use, more weight updates per epoch |
| `workers` | 2 | leaves CPU cores for the training itself |
| `cache` | ram | images are decoded once instead of every epoch (Ultralytics checks free RAM first) |

The first lines of output confirm it:

```text
No GPU in use: training on the CPU (20 threads).
CPU defaults from configs/train_cpu.yaml: imgsz=416, batch=8, workers=2, cache=ram
```

Anything you pass on the command line still wins, for example `--imgsz 640` or `cache=false`. Edit
`configs\train_cpu.yaml` to change the CPU defaults, or pass `--cpu-config none` to train on the CPU with
`train.yaml` settings only.

How long it takes depends on the CPU, the number of images, `imgsz` and the model size. Measured on a
12th-generation Core i7 (20 threads), the `n` model at 416 needs about 9 seconds per 100 training images per
epoch, including validation; the demo (84 images, 10 epochs) takes about 75 seconds. So 1,000 images for 100
epochs is roughly 2.5 hours. Expect `s` to be about 3× slower and `m` about 8×. To keep CPU training
practical:

- Use `yolo26n.pt` or `yolo26s.pt`. `m`, `l`, `x` are very slow on a CPU.
- Start with fewer epochs (`--epochs 50`) and let `patience` stop training early.
- Train at the size you will deploy at (320–416 for the Raspberry Pi) instead of 640.
- Close other heavy programs; PyTorch uses all CPU cores.
- Check the speed after the first epoch (the progress bar shows seconds per iteration) and adjust before
  committing to a long run.

To train on the CPU even on a GPU PC: `.\detect train --data tomato --device cpu`.

On a GPU PC, watch the first line of the Ultralytics output: `CUDA:0 (NVIDIA ...)` means the GPU is used.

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

The rest of this project's training and inference dependencies use permissive licenses (BSD, MIT, Apache
2.0).

`vendor/python/cpython-*/` contains the Microsoft Visual C++ runtime DLLs (`msvcp140.dll`,
`vcruntime140*.dll` and others), copied from Microsoft's redistributable package. Microsoft allows
distributing these files next to an application ("local deployment").

The labeling app X-AnyLabeling and its GUI library PyQt6 are licensed under **GPL-3.0**. It runs as a
separate program in its own environment and only reads and writes label files, so it does not change the
license of your models or of `detect`. If you redistribute the project folder, `vendor/wheels/win-label-*`
contains GPL-3.0 software: pass its license on (it is inside the wheels) and offer its source code
(available from PyPI and GitHub), or leave the labeling bundle out (section 4).

## 16. Rebuilding the bundle (maintainers only)

Normal use never needs this section: the folder already contains the complete bundle. Rebuild it only to
change versions, add packages or add platforms. This is the one step that needs internet, and it runs on a
Windows PC with any Python installed:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\prepare_offline.ps1
```

It downloads the portable Python and adds the latest Microsoft Visual C++ runtime to it (extracted from
`vc_redist.x64.exe`, nothing is installed), resolves exact versions into `requirements\lock\`, downloads all
wheels into `vendor\wheels\`, the weights and fonts, removes wheels that are no longer locked, and finally rebuilds
`.venv` on that PC from the bundle to prove it installs offline. Files that already exist are skipped. Then
publish the update (below) or copy the updated folder to the machines, and run their setup script again.

| Option | Default | Meaning |
|---|---|---|
| `-Targets windows,pi,labeler` | all three | which bundles to build (`labeler` = X-AnyLabeling) |
| `-WindowsBuilds cu130,cpu` | `cu130,cpu` | PyTorch builds for Windows. Add `cu126` for older NVIDIA GPUs (GTX 10-series) or drivers that cannot be updated (`nvidia-smi` shows CUDA 12.x; needs driver 528+). Its torch wheel is 2.4 GB, over GitHub's 2 GB LFS file limit: keep it out of git and copy `vendor\wheels\win-cu126-*` to the PC that needs it. Setup uses the highest CUDA bundle in the folder, so that PC should have only the `cu126` one |
| `-WindowsPython 3.10` | `3.10` | portable Python version for Windows (3.10–3.13) |
| `-PiPython 3.13,3.11` | `3.13,3.11` | Python versions for Raspberry Pi bundles |
| `-LabelerPython 3.12` | `3.12` | portable Python version for the labeling app (3.11–3.13) |
| `-Weights yolo26n,yolo26s` | all five | pretrained weights to include |
| `-Python <path>` | `python` | any Python on the online PC, only used to run the download tools |
| `-NoVenv` | off | skip rebuilding `.venv` on the online PC |

Versions are pinned in `requirements\common.in`, `requirements\export.in` (Windows-only export tools),
`requirements\pi-bookworm.in` (`numpy<2` for the Bookworm bundle),
`requirements\label.in` (the labeling app; `detect/labeling.py` is tested with that version) and at
the top of `scripts\prepare_offline.ps1` (`$TorchVersion`, `$TorchvisionVersion`, weights release). Add
packages to the `.in` files and re-run the script.

Python 3.10 reached end of life in October 2026. To move Windows to Python 3.12, run the script with
`-WindowsPython 3.12`; it bundles portable Python 3.12 and builds `win-*-py312` wheels. Delete the old
`vendor\wheels\win-*-py310` folders, `vendor\python\cpython-3.10.*` and
`requirements\lock\win-*-py310.txt` afterwards.

**Publishing a rebuilt bundle to git.** Git LFS must be installed (`git lfs install`). `.gitattributes`
already routes `*.whl` and `*.pt` to LFS and keeps `vendor/python/` as normal files, so the usual commands
work:

```powershell
git add -A
git status --short          # check: new wheels (A), removed old ones (D), lock files (M)
git commit -m "Update bundle: ..."
git push
```

- `git lfs ls-files` lists what is stored in LFS. A wheel or weight file that is **not** in that list would
  be pushed as a normal file, and GitHub rejects normal files over 100 MB.
- GitHub limits a single LFS file to 2 GB. The CUDA PyTorch wheel is 1.9 GB; a future version that is larger
  cannot be pushed to GitHub (keep that bundle out of git and copy it separately).
- Old wheels stay in the repository history and keep using LFS storage after they are replaced. A full
  rebuild adds up to about 3 GB each time.
- Pushing a few GB takes a while (the first push took about an hour on a 6 Mbit/s upload). The LFS upload
  can be resumed: if the push fails, run `git push` again and finished files are skipped.

## 17. Troubleshooting

| Problem | Fix |
|---|---|
| `Model 'xyz' not found ... cannot be downloaded` | Use a bundled name (`yolo26n.pt` ...), a run folder, or a file path |
| `No Windows bundle` / `No bundled Python` | The folder was copied incompletely. Copy the whole folder again |
| `... files are Git LFS pointers` | The repository was cloned without Git LFS. Run `git lfs install` and `git lfs pull` (needs internet once) |
| `weights\yolo26x.pt was not downloaded (it is a Git LFS pointer)` | Partial clone: run the `git lfs pull --include ...` command shown, or use a downloaded model |
| `git clone` stops with an LFS download or quota error | GitHub's monthly LFS allowance is used up: wait for the next month, raise the limit under GitHub **Settings → Billing**, or copy the folder instead |
| `git add`: `unable to write file .git/objects/...: Invalid argument` or LFS `Unable to move ...` | Antivirus is scanning the files git is writing. Run `git add` again (finished files are kept), add the files one folder at a time, or exclude the project folder from real-time scanning |
| `git push`: `RPC failed; HTTP 408` | The upload timed out. Run `git -c http.postBuffer=1048576000 push`; LFS files that were already uploaded are skipped |
| `detect label`: `Labeling tool not installed` | Run `setup_windows.ps1` again (without `-NoLabeler`) |
| `detect label`: `The labeling tool is bundled for Windows only` | Label on a Windows PC and copy the folder, or use another tool (section 8.3) |
| `detect label`: `The model knows none of the classes ...` | `--model` must know at least one class of `classes.txt` (by name). Use an earlier run trained on these classes |
| Setup: `Labeler skipped: ... wheels ... were not downloaded` | Partial clone: run the `git lfs pull --include ...` command shown, then setup again |
| `detect label`: `classes.txt already lists ...` | The folder is already labeled with other classes. Leave out `--classes`, or edit `classes.txt` by hand (add new classes at the end only) |
| `WARNING: ignored boxes with labels not in classes.txt` | Boxes from an older class list or another tool. Open the images in the app and change their class (`Ctrl+E`) |
| The AI assist model list does not show your model | Run `detect label` with `--model` (without `--no-assist`); or press `Ctrl+A`, choose *Load Custom Model* and select `<run>\weights\best.xanylabeling.yaml` |
| Pi: `No bundle for Python X` | Use Raspberry Pi OS Trixie (3.13) or Bookworm (3.11), or add the version to the bundle (section 16) |
| `device` shows CPU on a GPU PC | Install/update the NVIDIA driver (580+), then run `setup_windows.ps1` again. GTX 10-series and older need a `cu126` bundle (section 16) |
| `CUDA out of memory` | Lower `--batch` (8, 4) or `--imgsz`, or use `--batch -1` |
| Windows: `BrokenPipeError` / `DataLoader worker exited` | `workers=0`, or lower `workers` |
| Training is very slow on CPU | See section 9.4: `yolo26n`/`yolo26s`, `--imgsz 320`, fewer epochs |
| CPU training uses too much RAM | Set `cache: false` in `configs\train_cpu.yaml` or pass `cache=false` |
| mAP stays near 0 | Check labels: run `dataset check`, open `train_batch0.jpg` to see if boxes are on the objects. Wrong class order in `classes.txt` is a common cause |
| Many false detections | Raise `--conf`, add background images and hard negatives to the training set |
| Pi: `ImportError: libGL.so.1` | Use Raspberry Pi OS Desktop, or install the `libgl1` package (download the `.deb` online, `sudo apt install ./libgl1*.deb`) |
| Pi: Picamera2 fails with a numpy error (`compiled using NumPy 1.x cannot be run in NumPy 2.x`, `numpy.dtype size changed`) | The system Picamera2 and the venv's numpy disagree. The Bookworm bundle ships numpy 1.26 for this; check `.venv/bin/python -c "import numpy; print(numpy.__version__)"` and run `bash scripts/setup_pi.sh --recreate`. On Trixie the system packages use numpy 2, matching the bundle. A USB webcam (`--source 0`) does not use Picamera2 |
| Pi: `--show` fails | No desktop session. Run without `--show` (results are saved), or from the Pi desktop / VNC |
| PowerShell: "running scripts is disabled" | Use `powershell -ExecutionPolicy Bypass -File ...` as shown, and `.\detect` (a `.cmd` file, not affected) |
| `torch NOT WORKING: [WinError 1114] ... c10.dll` (or `WinError 126`) | The Visual C++ runtime is too old. The bundled Python folders contain a current copy (`msvcp140.dll` and others in `vendor\python\cpython-*`); if `detect check` says it is missing, copy the folder again or `git pull`. Installing the latest *Microsoft Visual C++ Redistributable (x64)* also fixes it |
| `UserWarning: cudaGetDeviceCount() returned cudaErrorNotSupported` | Harmless on PCs without an NVIDIA GPU: the CUDA build of PyTorch is falling back to the CPU |
| `WARNING Ultralytics settings updated to the latest schema` | Shown once after setup or after moving the folder; the project paths are kept |
| Need internet features temporarily | Set `YOLO_OFFLINE=false` (PowerShell: `$env:YOLO_OFFLINE="false"`) before running |

## 18. Command reference

```text
detect check [--smoke]
detect dataset demo   [--name demo] [--count 200] [--size 640] [--seed 0]
detect dataset split  SOURCE --name NAME [--classes ...] [--val 0.2] [--test 0.0] [--seed 0] [--move] [--overwrite]
detect dataset check  DATA
detect label   FOLDER [--classes ...] [--model MODEL] [--conf 0.25] [--imgsz N] [--device D] [--overwrite]
               [--no-assist] [--convert-only]                                                    (Windows)
detect train   [--data DATA] [--model yolo26n.pt] [--config train.yaml] [--cpu-config train_cpu.yaml|none]
               [--epochs N] [--imgsz N] [--batch N] [--device D] [--workers N] [--patience N] [--name NAME]
               [--resume RUN] [key=value ...]
detect val     --model MODEL [--data DATA] [--split val|test|train] [--imgsz N] [--batch N] [--conf X] [--iou X]
               [--device D] [--name NAME] [key=value ...]
detect predict --model MODEL --source SOURCE [--conf X] [--iou X] [--imgsz N] [--classes ...] [--max-det N]
               [--show] [--no-save] [--save-txt] [--save-crop] [--track] [--device D]
               [--cam-width W] [--cam-height H] [--name NAME] [key=value ...]
detect export  --model MODEL [--format ncnn] [--imgsz N] [--half] [--int8] [--batch N] [--device cpu] [key=value ...]
```

`DATA` = dataset name under `datasets/` or a `data.yaml` path. `MODEL` = run folder, `.pt` file, bundled
weight name, or exported model. Run any command with `-h` for help.

## 19. Further reading

`docs/papers/` contains YOLO26 papers as PDFs, so they are available offline (all CC BY 4.0; sources and
attribution in [docs/papers/README.md](papers/README.md)):

| Paper | Useful for |
|---|---|
| `ultralytics-yolo26-official-paper.pdf` | the official description of YOLO26 by Ultralytics: why it needs no NMS, MuSGD (`optimizer=auto`, section 9), ProgLoss and STAL (small objects) |
| `yolo26-architecture-overview.pdf` | the network structure layer by layer, if you want to modify a model YAML |
| `yolo26-architectural-enhancements-benchmarking.pdf` | export formats and INT8/FP16 quantization (section 12) |
| `yolo26-edge-deployment-raspberry-pi5-aquaculture.pdf` | Raspberry Pi 5 speeds per model size, and dataset size vs accuracy (section 8) |
| `yolo26-cuh-tomato-ripeness-greenhouse-frontiers.pdf` | a tomato ripeness detector built on YOLO26n: classes, dataset size and results to compare with |

Online documentation (needs internet): [docs.ultralytics.com](https://docs.ultralytics.com/models/yolo26/).
