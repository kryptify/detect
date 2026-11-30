"""Live detection from the Raspberry Pi camera (Camera Module via Picamera2)."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path


def _frames(width: int, height: int):
    try:
        from picamera2 import Picamera2
    except ImportError:
        raise SystemExit(
            "Picamera2 is not available. On Raspberry Pi OS it is preinstalled; create .venv with "
            "scripts/setup_pi.sh (it enables system packages). For USB webcams use --source 0 instead."
        ) from None

    cam = Picamera2()
    # Picamera2's "RGB888" format is stored in B, G, R byte order, which is what OpenCV and YOLO expect.
    cam.configure(cam.create_preview_configuration(main={"format": "RGB888", "size": (width, height)}))
    cam.start()
    try:
        while True:
            yield cam.capture_array()
    finally:
        cam.stop()


def run_picamera(model, kw: dict, track: bool = False, width: int = 1280, height: int = 720) -> int:
    """Run detection on Picamera2 frames until Ctrl+C (or 'q' in the preview window)."""
    import cv2

    show = bool(kw.pop("show", False))
    save = bool(kw.pop("save", False))
    project, name = Path(kw.pop("project")), kw.pop("name")
    for k in ("save_txt", "save_crop"):
        kw.pop(k, None)
    run = model.track if track else model.predict
    if track:
        kw.setdefault("persist", True)

    writer = None
    video = None
    if save:
        project.mkdir(parents=True, exist_ok=True)
        video = project / f"{name}-picam-{time.strftime('%Y%m%d-%H%M%S')}.mp4"

    frames, t0, counts = 0, time.perf_counter(), Counter()
    print("Running on the Pi camera. Press Ctrl+C to stop" + (" or 'q' in the window." if show else "."))
    try:
        for frame in _frames(width, height):
            r = run(frame, verbose=False, **kw)[0]
            frames += 1
            found = Counter(r.names[int(c)] for c in r.boxes.cls.tolist())
            counts.update(found)
            if show or save:
                annotated = r.plot()
                if save:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
                    writer.write(annotated)
                if show:
                    cv2.imshow("detect (q to quit)", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            if frames % 10 == 0:
                fps = frames / (time.perf_counter() - t0)
                print(f"frame {frames}  {fps:.1f} FPS  {dict(found) or 'no detections'}")
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    print(f"\nProcessed {frames} frames. Detections: {dict(counts) or 'none'}")
    if video and video.exists():
        print(f"Video saved to {video}")
    return 0
