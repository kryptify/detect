# vendor

The offline bundle. Everything the project needs at run time is here; nothing is downloaded. It is
(re)built by `scripts/prepare_offline.ps1` and committed to the repository (wheels via Git LFS).

- `wheels/<target>/` — every Python package for that platform, installed with `pip --no-index`:
  - `win-cu130-py310` — Windows with an NVIDIA GPU
  - `win-cpu-py310` — Windows without an NVIDIA GPU
  - `pi-aarch64-py313`, `pi-aarch64-py311` — Raspberry Pi OS Trixie / Bookworm
  - `win-label-py312` — the labeling app X-AnyLabeling (GPL-3.0), installed into `.venv-label`
- `python/cpython-3.10.*/` — portable Python for Windows, used by `scripts/setup_windows.ps1`.
- `python/cpython-3.12.*/` — portable Python for the labeling app.
- Both portable Pythons also contain the Microsoft Visual C++ runtime DLLs (`msvcp140.dll`,
  `vcruntime140*.dll`, ...), so packages do not depend on the version installed in Windows.
- `Ultralytics/` — Ultralytics config folder (`YOLO_CONFIG_DIR` points at `vendor/`): label fonts and
  `settings.json` with paths into this project.
