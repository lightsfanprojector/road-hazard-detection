# Road Hazard Detection — Traffic Cones & Potholes

A small end-to-end object-detection project: a synthetic photorealistic dataset
is generated with SDXL-Turbo, auto-labelled, and used to fine-tune
[Ultralytics YOLO26n](https://docs.ultralytics.com/) for detecting **traffic
cones** and **potholes** on roads.

Class names are always emitted as words (`traffic_cone`, `pothole`), never
numeric ids — in the dataset YAML, terminal output and annotated images.

![Dataset contact sheet](preview/contact_sheet.jpg)

## Dataset

| Split | Images | Notes |
|-------|--------|-------|
| train | 128 | mixed cone / pothole / background |
| val   | 32  | 14 cone, 14 pothole, 4 background |

- **160 images**, 640×640 PNG, YOLO format labels in `dataset/labels/`
- **248 boxes**: 122 `traffic_cone`, 126 `pothole`
- Background images have empty (0-byte) label files on purpose
- Images were generated from text prompts and from the real road photos as
  *style* references (different positions, angles and lighting — not copies)

`dataset/data.yaml`:

```yaml
train: images/train
val: images/val
nc: 2
names: ['traffic_cone', 'pothole']
```

## Model

YOLO26n fine-tuned for 25 epochs (`imgsz=640`, `batch=8`, MPS/CPU).

Validation on the 32-image val split (58 instances):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|-------|-----------|--------|-------|----------|
| all | 0.857 | 0.773 | 0.858 | 0.667 |
| traffic_cone | 1.000 | 0.869 | 0.997 | 0.810 |
| pothole | 0.713 | 0.677 | 0.719 | 0.524 |

The trained checkpoint is **not committed** (`*.pt` is gitignored). Run
`python train.py` to produce `runs/road_yolo26n/weights/best.pt`, which
`predict.py` loads by default.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Apple Silicon, MPS is used automatically when available.

## Predicting

```bash
python predict.py path/to/image.jpg
python predict.py https://example.com/photo.jpg --conf 0.4
python predict.py image.jpg --save-txt   # also write YOLO label files
```

Annotated results go to `predictions/<name>_pred.jpg`.

Example:

```
Detections : 1  (conf >= 0.25)
   1. pothole: 0.82  xyxy=(424,453,574,536)
```

## Training

```bash
python train.py
```

This downloads `yolo26n.pt` if needed and writes
`runs/road_yolo26n/weights/best.pt` plus `results.csv` metrics.

## Regenerating / extending the dataset

The generation pipeline uses `diffusers` with SDXL-Turbo (no API keys) and
labelling heuristics that detect the orange cone body while excluding its
contact shadow, and bright low-saturation water patches for potholes.

| Script | Purpose |
|--------|---------|
| `generate_data.py` | Main generator: text prompts, auto-labelling, verification, `data.yaml` writer |
| `generate_extra_style.py` | Generates extra images from the road photos as style references |
| `generate_feedback_previews.py` | Preview driver + water-puddle pothole detector |
| `generate_reference_previews.py` | Reference-image preview script |
| `predict.py` | Inference with word labels |
| `train.py` | 25-epoch YOLO26n fine-tune |

Example:

```bash
python generate_data.py --tasks cone,pothole,background --train 40 --val 10 --n-pothole 50 --n-bg 20
python generate_extra_style.py     # 20 more cones + 20 more potholes
```

Generation runs locally (~3–6 s/image at 1024², downscaled to 640×640). The
real reference photos used for style transfer are **not** included in this
repository.

## Repository layout

```
dataset/            images/, labels/, data.yaml
preview/            previews and dataset contact sheet
runs/road_yolo26n/  training metrics (weights are gitignored)
generate_*.py       synthetic data generation
predict.py          inference
train.py            fine-tuning
requirements.txt
```
