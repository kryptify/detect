# vendor

Offline bundle created by `scripts/prepare_offline.ps1` (not stored in git):

- `wheels/<target>/` — every Python package for that platform, installed with `pip --no-index`.
- `wheels/windows-target.txt`, `wheels/pi-target.txt` — which wheel folder each setup script uses.
- `Ultralytics/` — Ultralytics config folder (`YOLO_CONFIG_DIR` points at `vendor/`): label fonts and
  `settings.json` with paths into this project.
- `python/` — Python installer for offline Windows PCs.
