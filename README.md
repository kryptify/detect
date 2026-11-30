# detect

Train and run custom object detectors (for example ripe tomatoes and peppers) with
[Ultralytics YOLO26](https://docs.ultralytics.com/), fully offline.

Once prepared, the project folder contains everything it needs to run: Python wheels for Windows
(NVIDIA GPU) and Raspberry Pi 5, YOLO26 pretrained weights, fonts and a Python installer.

**Full instructions: [docs/MANUAL.md](docs/MANUAL.md)**

## Quick start

On a Windows PC **with internet**, once:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\prepare_offline.ps1
```

Then copy the folder to the offline machine and set it up:

```powershell
# Windows
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

```bash
# Raspberry Pi 5 (64-bit Raspberry Pi OS)
bash scripts/setup_pi.sh
```

Typical workflow (Windows shown; on the Pi use `./detect.sh` instead of `.\detect`):

```powershell
.\detect check --smoke                                    # verify the installation
.\detect dataset split D:\labeled\tomato --name tomato    # build a dataset from labeled images
.\detect train --data tomato --model yolo26s.pt           # train
.\detect val --model runs\train\tomato-yolo26s            # measure accuracy
.\detect predict --model runs\train\tomato-yolo26s --source D:\photos
.\detect export --model runs\train\tomato-yolo26s --format ncnn   # fast model for the Pi
```

Try the whole pipeline without your own data: `.\detect dataset demo`, then
`.\detect train --data demo --epochs 10 --imgsz 320`.

## Layout

| Path | Contents |
|---|---|
| `detect/` | Python package behind the `detect` command |
| `configs/train.yaml` | default training settings |
| `datasets/` | your datasets (`datasets/<name>/data.yaml`) |
| `weights/` | pretrained YOLO26 weights (bundled) |
| `runs/` | training, validation and prediction outputs |
| `vendor/` | offline wheels, fonts, Python installer (bundled) |
| `requirements/` | dependency inputs and exact lock files per platform |
| `scripts/` | prepare (online) and setup (offline) scripts |

## License

Ultralytics YOLO is licensed under AGPL-3.0. Distributing a product that contains it requires releasing
your source code under AGPL-3.0 or buying an Ultralytics Enterprise License. See the manual, section 15.
