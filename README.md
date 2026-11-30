# detect

Train and run custom object detectors (for example ripe tomatoes and peppers) with
[Ultralytics YOLO26](https://docs.ultralytics.com/), completely offline, on an NVIDIA GPU or on the CPU.

This folder already contains everything it needs: a portable Python, all Python packages for Windows
(NVIDIA CUDA and CPU-only builds) and Raspberry Pi, the YOLO26 pretrained weights and fonts. Nothing has to
be downloaded or installed, and no internet connection is ever required.

**Full instructions: [docs/MANUAL.md](docs/MANUAL.md)**

## Quick start

Copy this folder to the machine, then set it up once (takes about a minute, offline):

```powershell
# Windows 10/11: picks the NVIDIA (CUDA) or CPU build automatically
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

```bash
# Raspberry Pi (64-bit Raspberry Pi OS Trixie or Bookworm)
bash scripts/setup_pi.sh
```

Typical workflow (Windows shown; on the Pi use `./detect.sh` instead of `.\detect`):

```powershell
.\detect check --smoke                                    # verify the installation
.\detect dataset split D:\labeled\tomato --name tomato    # build a dataset from labeled images
.\detect train --data tomato --model yolo26s.pt           # train (GPU if available, otherwise CPU)
.\detect val --model runs\train\tomato-yolo26s            # measure accuracy
.\detect predict --model runs\train\tomato-yolo26s --source D:\photos
.\detect export --model runs\train\tomato-yolo26s --format ncnn   # fast model for the Pi
```

Try the whole pipeline without your own data: `.\detect dataset demo`, then
`.\detect train --data demo --epochs 10`.

## Layout

| Path | Contents |
|---|---|
| `detect/` | Python package behind the `detect` command |
| `configs/train.yaml` | default training settings |
| `configs/train_cpu.yaml` | extra settings applied automatically when training on the CPU |
| `datasets/` | your datasets (`datasets/<name>/data.yaml`) |
| `weights/` | pretrained YOLO26 weights (bundled) |
| `runs/` | training, validation and prediction outputs |
| `vendor/` | portable Python, offline wheels, fonts (bundled) |
| `requirements/` | dependency inputs and exact lock files per platform |
| `scripts/` | setup scripts (offline) and the bundle rebuild script (maintainers, online) |

The large bundled files (`vendor/`, `weights/*.pt`) are not stored in git. Distribute the project by copying
the folder (or a zip of it), not by cloning the repository.

## License

Ultralytics YOLO is licensed under AGPL-3.0. Distributing a product that contains it requires releasing
your source code under AGPL-3.0 or buying an Ultralytics Enterprise License. See the manual, section 15.
