"""
Fetch pretrained YOLO11 license-plate weights.

Downloads a YOLO11 model fine-tuned for license-plate detection from the
Hugging Face Hub and saves it to models/license_plate_yolo11.pt.

Usage:
    python src/get_weights.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

# Use the Windows certificate store for TLS. Needed on machines where an
# antivirus / corporate proxy intercepts HTTPS with a private root CA that
# isn't in Python's bundled certifi store.
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

from huggingface_hub import hf_hub_download

# YOLO11 license-plate weights (single class: 'License_Plate'), fine-tuned by
# morsetechlab on a Roboflow LPR dataset. We prefer the small (s) variant for a
# good accuracy/speed balance on a 6GB GPU, falling back to nano (n).
REPO_ID = "morsetechlab/yolov11-license-plate-detection"
FILENAMES = [
    "license-plate-finetune-v1s.pt",
    "license-plate-finetune-v1n.pt",
]

DEST = Path("models/license_plate_yolo11.pt")


def _download(filename: str, dest: Path) -> bool:
    try:
        print(f"[get_weights] Downloading {filename} from {REPO_ID} ...")
        cached = hf_hub_download(repo_id=REPO_ID, filename=filename)
        shutil.copy(cached, dest)
        size_mb = dest.stat().st_size / 1024**2
        print(f"[get_weights] Saved {size_mb:.1f} MB -> {dest}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[get_weights] Failed: {exc}")
        return False


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"[get_weights] Already present: {DEST}")
        return
    for filename in FILENAMES:
        if _download(filename, DEST):
            return
    print("[get_weights] ERROR: could not download weights from any source.")
    sys.exit(1)


if __name__ == "__main__":
    main()
