"""Generate approval previews in the style of the user's pothole reference.

Creates 2 cone + 2 pothole images with top-down / low-oblique angles,
hyper-realistic wet-road styling, and labelled bounding boxes.

Output: preview/approval/<category>_<n>.png (annotated)
        preview/approval/raw/<category>_<n>.png (clean image)
        preview/approval/manifest.txt (prompts + boxes)
"""

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import AutoPipelineForText2Image
from PIL import Image, ImageDraw, ImageFont

from generate_data import (
    CLASS_NAMES, _nms, generate_photo, label_photo, load_diffusion_pipe,
    pothole_dark_boxes,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "preview" / "approval"
SIZE = 640

PREVIEWS = [
    ("cone", 1,
     "raw candid photograph of a narrow wet rural road lined with dark trees, "
     "a single orange traffic cone with white reflective stripes in the foreground, "
     "gloomy overcast light, hyperrealistic, DSLR, eye level, sharp focus"),
    ("cone", 2,
     "high angle downward photograph looking at a single orange traffic cone on wet "
     "asphalt road, overcast daylight, hyperrealistic, realistic texture, DSLR, "
     "sharp focus"),
    ("pothole", 1,
     "same narrow wet rural road lined with dark trees, many separate round "
     "water-filled potholes scattered across the dark asphalt, pale sky reflected "
     "in the holes, gloomy overcast light, hyperrealistic, DSLR, low angle looking "
     "down the road, sharp focus"),
    ("pothole", 2,
     "top down view of the wet rural road, several separate round water-filled "
     "potholes on dark asphalt, pale sky reflections, overcast daylight, "
     "hyperrealistic, DSLR, sharp focus"),
]


def bright_puddle_boxes(img):
    arr = np.asarray(img.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    local = cv2.blur(blur, (81, 81))
    diff = blur.astype(np.int16) - local.astype(np.int16)
    mask = (((diff > 28) & (blur > 120)).astype(np.uint8)) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    h, w = mask.shape
    boxes = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        frac = area / (w * h)
        if frac < 0.0005 or frac > 0.12:
            continue
        if not (0.30 <= bh / max(1, bw) <= 3.0):
            continue
        if area / max(1, bw * bh) < 0.35:
            continue
        # ignore sky / trees above the road and the image borders
        if y < 0.25 * h or y + bh > 0.99 * h or x < 0.03 * w or x + bw > 0.97 * w:
            continue
        boxes.append((float(x), float(y), float(x + bw), float(y + bh)))
    return boxes


def pothole_boxes(img):
    h, w = img.size[1], img.size[0]
    candidates = bright_puddle_boxes(img) + pothole_dark_boxes(img)
    boxes = []
    for x0, y0, x1, y1 in candidates:
        bw, bh = x1 - x0, y1 - y0
        frac = bw * bh / (w * h)
        if not (0.0005 <= frac <= 0.045):
            continue
        if not (0.40 <= bh / max(1, bw) <= 2.5):
            continue
        if y0 < 0.20 * h:
            continue
        boxes.append((x0, y0, x1, y1))
    return _nms(boxes, 0.35)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    pipe, device = load_diffusion_pipe()
    from diffusers import AutoPipelineForImage2Image

    i2i = AutoPipelineForImage2Image.from_pipe(pipe)
    ref = Image.open(ROOT / "predictions" / "Pothole-damage_pred.jpg").convert("RGB")
    ref = ref.resize((1024, 1024), Image.LANCZOS)
    rng = random.Random(7)
    manifest = []

    for category, idx, prompt in PREVIEWS:
        gen = torch.Generator("cpu").manual_seed(rng.randrange(1 << 31))
        if category == "pothole":
            # Use the supplied reference photo as the image-to-image starting point.
            strength = 0.45 if idx == 1 else 0.70
            photo = i2i(
                prompt=prompt, image=ref, strength=strength,
                num_inference_steps=4, guidance_scale=0.0,
                generator=gen, width=1024, height=1024,
            ).images[0]
        else:
            photo, _ = generate_photo(
                pipe, device, rng, 4, 0.0, 1024, prompt=prompt
            )
        img = photo.resize((SIZE, SIZE), Image.LANCZOS)
        raw_path = OUT / "raw" / f"{category}_{idx}.png"
        img.save(raw_path)

        if category == "cone":
            boxes, cid = label_photo(img, conf=0.10), 0
        else:
            boxes, cid = pothole_boxes(img), 1

        ann = img.copy()
        d = ImageDraw.Draw(ann)
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 18)
        except OSError:
            font = ImageFont.load_default()
        for x0, y0, x1, y1 in boxes:
            d.rectangle([x0, y0, x1, y1], outline=(0, 255, 80), width=3)
            label = CLASS_NAMES[cid]
            tw = d.textlength(label, font=font)
            ly = max(0, y0 - 22)
            d.rectangle([x0, ly, x0 + tw + 10, ly + 22], fill=(0, 255, 80))
            d.text((x0 + 5, ly + 2), label, fill=(0, 0, 0), font=font)
        ann.save(OUT / f"{category}_{idx}.png")

        manifest.append(
            f"{category}_{idx}\n  prompt: {prompt}\n  boxes ({len(boxes)}): "
            + ", ".join(f"({x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f})" for x0, y0, x1, y1 in boxes)
        )
        print(f"{category}_{idx}: {len(boxes)} boxes -> {OUT / f'{category}_{idx}.png'}")

    (OUT / "manifest.txt").write_text("\n\n".join(manifest) + "\n")
    print(f"Manifest: {OUT / 'manifest.txt'}")


if __name__ == "__main__":
    main()
