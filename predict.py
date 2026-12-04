#!/usr/bin/env python3
"""
predict.py - run the trained 2-class road-scene detector on an image.

Classes: traffic_cone, pothole. Terminal output and the saved
annotated image always show the class word (never a numeric class id).

Usage
-----
    .venv/bin/python predict.py path/to/image.jpg
    .venv/bin/python predict.py https://example.com/photo.jpg
    .venv/bin/python predict.py "~/Desktop/my photo.png" --conf 0.4
    .venv/bin/python predict.py            # prompts you to paste an address

The annotated result is written to ./predictions/<name>_pred.jpg and every
detection is printed to the terminal. Add --save-txt to also write the boxes
as normalised YOLO labels next to the prediction.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "runs" / "road_yolo26n" / "weights" / "best.pt"
OUT_DIR = ROOT / "predictions"
CLASS_NAMES = ["traffic_cone", "pothole"]


def class_name(names, cid: int) -> str:
    """Always resolve a class id to its readable word."""
    name = names.get(cid) if isinstance(names, dict) else None
    if isinstance(name, str) and not name.isdigit():
        return name
    if 0 <= cid < len(CLASS_NAMES):
        return CLASS_NAMES[cid]
    return "object"


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def resolve_source(address: str) -> tuple[Path, bool]:
    """Return (local_path, is_temporary). Accepts paths and http(s) URLs."""
    address = address.strip().strip("'\"")
    if address.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(address)
        suffix = Path(parsed.path).suffix or ".jpg"
        stem = Path(urllib.parse.unquote(parsed.path)).stem or "image"
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in stem)[:60] or "image"
        tmp = Path(tempfile.mkdtemp(prefix="cone_pred_")) / f"{safe}{suffix}"
        print(f"Downloading {address} ...")
        req = urllib.request.Request(address, headers={"User-Agent": "Mozilla/5.0"})
        try:
            import certifi
            import ssl

            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = None
        try:
            with urllib.request.urlopen(req, timeout=30, context=ctx) as resp, tmp.open("wb") as f:
                f.write(resp.read())
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"Could not download '{address}': {exc}") from exc
        return tmp, True

    path = Path(address).expanduser()
    if not path.is_absolute():
        # try as given, then relative to the project folder
        if not path.exists():
            path = ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    return path, False


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_boxes(image: Image.Image, boxes, names: dict) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    font = load_font(max(14, int(min(out.size) * 0.028)))
    width = max(2, int(min(out.size) * 0.005))

    for box in boxes:
        x0, y0, x1, y1 = (float(v) for v in box.xyxy[0].tolist())
        conf = float(box.conf[0])
        name = class_name(names, int(box.cls[0]))
        label = f"{name}: {conf:.2f}"

        draw.rectangle([x0, y0, x1, y1], outline=(0, 255, 80), width=width)

        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ly = max(0, y0 - th - 8)
        draw.rectangle([x0, ly, x0 + tw + 10, ly + th + 8], fill=(0, 255, 80))
        draw.text((x0 + 5, ly + 2), label, fill=(0, 0, 0), font=font)

    return out


def run(address: str, model_path: Path, conf: float, save_txt: bool, out_dir: Path) -> int:
    path, temporary = resolve_source(address)
    try:
        image = Image.open(path).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Could not open image '{path}': {exc}") from exc

    device = pick_device()
    model = YOLO(str(model_path))
    results = model.predict(image, conf=conf, device=device, verbose=False)[0]

    boxes = results.boxes
    names = results.names

    print(f"\nImage      : {path}  ({image.width}x{image.height})")
    print(f"Model      : {model_path}")
    print(f"Device     : {device}")
    print(f"Detections : {len(boxes)}  (conf >= {conf})")

    if len(boxes) == 0:
        print("  no objects found")
    else:
        for i, box in enumerate(boxes, 1):
            x0, y0, x1, y1 = (float(v) for v in box.xyxy[0].tolist())
            cx, cy = float(box.xywh[0][0]), float(box.xywh[0][1])
            w, h = float(box.xywh[0][2]), float(box.xywh[0][3])
            name = class_name(names, int(box.cls[0]))
            print(
                f"  {i:2d}. {name}: {float(box.conf[0]):.2f}  "
                f"xyxy=({x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f})"
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{path.stem}_pred.jpg"
    draw_boxes(image, boxes, names).save(out_path, quality=95)
    print(f"\nSaved      : {out_path}")

    if save_txt:
        txt_path = out_path.with_suffix(".txt")
        iw, ih = image.size
        lines = []
        for box in boxes:
            cx, cy = float(box.xywh[0][0]), float(box.xywh[0][1])
            w, h = float(box.xywh[0][2]), float(box.xywh[0][3])
            lines.append(
                f"{int(box.cls[0])} {cx / iw:.6f} {cy / ih:.6f} "
                f"{w / iw:.6f} {h / ih:.6f}"
            )
        txt_path.write_text("\n".join(lines) + ("\n" if lines else ""))
        print(f"Labels     : {txt_path}")

    if temporary:
        path.unlink(missing_ok=True)
    return len(boxes)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Predict traffic cones in an image with the trained YOLO26n model."
    )
    ap.add_argument(
        "image",
        nargs="*",
        help="image path or http(s) URL (omit to be prompted)",
    )
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="path to .pt weights")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    ap.add_argument("--out", default=str(OUT_DIR), help="output folder")
    ap.add_argument("--save-txt", action="store_true", help="also write YOLO labels")
    args = ap.parse_args()

    model_path = Path(args.model).expanduser()
    if not model_path.exists():
        raise SystemExit(
            f"Model not found: {model_path}\nRun 'python train.py' first, "
            "or pass --model /path/to/best.pt"
        )

    addresses = args.image
    if not addresses:
        try:
            pasted = input("Paste image path or URL: ")
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(1)
        if not pasted.strip():
            sys.exit("No image given.")
        addresses = [pasted]

    total = 0
    for address in addresses:
        total += run(address, model_path, args.conf, args.save_txt, Path(args.out).expanduser())
    print(f"\nDone. {total} detection(s) across {len(addresses)} image(s).")


if __name__ == "__main__":
    main()
