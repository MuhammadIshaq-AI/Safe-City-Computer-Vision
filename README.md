# Safe-City Computer Vision — License Plate Recognition (ANPR)

Automatic Number Plate Recognition for road/traffic footage using **YOLO11**
(detection) + **EasyOCR** (text reading). Built to run on a CUDA GPU and to
hold up under mixed conditions (low light, glare, rain, motion blur).

## What it does

For every frame of a video it:
1. Detects license plates with a YOLO11 model fine-tuned for plates.
2. Crops each plate, enhances it (grayscale + upscale + CLAHE contrast).
3. Reads the plate text with EasyOCR.
4. Draws boxes + plate numbers and writes an annotated output video.

## Hardware / environment

- GPU: NVIDIA RTX 3050 Laptop (6 GB) — CUDA build of PyTorch required.
- Python 3.13 (Anaconda).

## Setup

```bash
# 1. GPU PyTorch (matches CUDA 12.x driver; works with newer drivers too)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. Everything else
pip install -r requirements.txt

# 3. Verify the GPU is visible
python src/check_gpu.py

# 4. Download pretrained YOLO11 plate weights -> models/license_plate_yolo11.pt
python src/get_weights.py
```

> **Note on SSL:** if downloads fail with `CERTIFICATE_VERIFY_FAILED`, an
> antivirus/proxy is intercepting HTTPS. The scripts use `truststore` to read
> the Windows certificate store, which resolves this. Install it with
> `pip install truststore` if missing.

## Run the detector on a video

```bash
python src/anpr.py --source videos/traffic.mp4 --weights models/license_plate_yolo11.pt
```

Output is written to `output/annotated.mp4`.

## Web POC (upload + detect UI)

Start the local server from the project root:

```bash
uvicorn src.server:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000** — drag & drop a traffic video and watch live
detection progress. Sightings are logged to `data/sightings.db` with location
and time. Police can search at **http://localhost:8000/police.html**.

For best speed, run **without** `--reload` after development (reload restarts
and re-loads models on every code change):

```bash
uvicorn src.server:app --host 0.0.0.0 --port 8000
```

### Useful flags

| Flag          | Default                          | Meaning                                  |
|---------------|----------------------------------|------------------------------------------|
| `--source`    | (required)                       | Input video path                         |
| `--weights`   | `models/license_plate_yolo11.pt` | YOLO11 plate weights                     |
| `--out`       | `output/annotated.mp4`           | Output video path                        |
| `--conf`      | `0.35`                           | Detection confidence threshold           |
| `--ocr-every` | `3`                              | Run OCR every N frames (1 = every frame) |
| `--no-ocr`    | off                              | Detection only (fast), skip text reading |

## Project layout

```
src/
  check_gpu.py     # environment sanity check
  get_weights.py   # download pretrained YOLO11 plate weights
  anpr.py          # detection + OCR + annotation pipeline
  server.py        # FastAPI web POC (upload + progress + results)
frontend/          # web UI (served by server.py)
data/              # SQLite sightings database (created at runtime)
uploads/           # uploaded videos (created at runtime)
models/            # weights (.pt)
videos/            # put input videos here
output/            # annotated results
```

## Model

Detection weights: `morsetechlab/yolov11-license-plate-detection` (YOLO11-s,
single class `License_Plate`, fine-tuned on a Roboflow LPR dataset).
