# datasets

One folder per dataset, each with a `data.yaml`:

```text
datasets/<name>/
├── data.yaml
├── images/train/  images/val/  images/test/
└── labels/train/  labels/val/  labels/test/
```

Create one from labeled images with `detect dataset split <folder> --name <name>`, or a synthetic test
dataset with `detect dataset demo`. See docs/MANUAL.md, section 8.
