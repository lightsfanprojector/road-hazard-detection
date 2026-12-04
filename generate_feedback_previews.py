"""New approval previews based on the user's feedback.

- Uses real photos in predictions/ as *style references*, not frames to copy.
- Varies pothole positions, camera angle and lighting.
- Improves road-surface realism (wet aggregate, gravel, cracks).
- Saves annotated previews directly in preview/ (no subfolder).
"""

import random
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoPipelineForImage2Image
from PIL import Image, ImageDraw, ImageFont

from generate_data import CLASS_NAMES, _nms, generate_photo, label_photo, load_diffusion_pipe
from generate_reference_previews import pothole_boxes

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "preview"
SIZE = 640
STEPS = 8

# (category, index, prompt, optional reference photo in predictions/, strength)
PREVIEWS = [
    ("pothole", 1,
     "top down view of dark cracked asphalt road with several separate round "
     "potholes at irregular positions, overcast daylight, hyperrealistic, "
     "realistic asphalt texture, DSLR, sharp focus",
     "JFDfyZHVboK2S4wWxGBToc3essg_pred.jpg", 0.65),
    ("pothole", 2,
     "a different section of wet country road, scattered round water-filled "
     "potholes in new positions, low angle, soft golden hour light, dark trees, "
     "hyperrealistic, realistic asphalt texture, sharp focus",
     "Pothole-damage_pred.jpg", 0.85),
    ("cone", 1,
     "high angle downward photo of a single orange traffic cone on cracked "
     "asphalt, realistic road texture, overcast daylight, hyperrealistic, "
     "DSLR, sharp focus",
     "JFDfyZHVboK2S4wWxGBToc3essg_pred.jpg", 0.55),
    ("cone", 2,
     "raw candid street-level photo of an orange traffic cone with white "
     "reflective stripes beside a wet road, realistic asphalt and gravel "
     "texture, overcast daylight, hyperrealistic, DSLR, sharp focus",
     "Traffic_Cones1_pred.jpg", 0.75),
]


def water_puddle_boxes(img):
    """Detect bright, low-saturation water patches against dark wet asphalt.

    Water-filled potholes are much wider than tall, so a wide aspect ratio is
    allowed; oversized merged regions are discarded.
    """
    import cv2

    arr = np.asarray(img.convert("RGB"))
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    h, w = v.shape
    mask = (((v > 145) & (s < 95)).astype(np.uint8)) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(z) for z in stats[i])
        frac = area / (w * h)
        if not (0.0006 <= frac <= 0.020):
            continue
        if not (0.25 <= bh / max(1, bw) <= 2.5):
            continue
        if area / max(1, bw * bh) < 0.45:
            continue
        if y < 0.20 * h:
            continue
        boxes.append((float(x), float(y), float(x + bw), float(y + bh)))
    return boxes


def road_pothole_boxes(img):
    """Puddles first; fall back to dark holes when no water is visible."""
    boxes = water_puddle_boxes(img)
    if not boxes:
        from generate_data import pothole_dark_boxes
        boxes = pothole_dark_boxes(img)
    return _nms(boxes, 0.30)[:12]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pipe, device = load_diffusion_pipe()
    i2i = AutoPipelineForImage2Image.from_pipe(pipe)
    rng = random.Random(4242)
    manifest = []

    for category, idx, prompt, ref_name, strength in PREVIEWS:
        gen = torch.Generator("cpu").manual_seed(rng.randrange(1 << 31))
        if ref_name:
            ref = Image.open(ROOT / "predictions" / ref_name).convert("RGB")
            ref = ref.resize((1024, 1024), Image.LANCZOS)
            photo = i2i(
                prompt=prompt, image=ref, strength=strength,
                num_inference_steps=STEPS, guidance_scale=0.0,
                generator=gen, width=1024, height=1024,
            ).images[0]
        else:
            photo, _ = generate_photo(
                pipe, device, rng, STEPS, 0.0, 1024, prompt=prompt
            )
        img = photo.resize((SIZE, SIZE), Image.LANCZOS)

        name = f"feedback_{category}_{idx}"
        img.save(OUT / f"{name}_raw.png")

        if category == "cone":
            boxes, cid = label_photo(img, conf=0.10), 0
        else:
            boxes, cid = road_pothole_boxes(img), 1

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
        ann.save(OUT / f"{name}.png")

        manifest.append(
            f"{name}\n  reference: {ref_name or 'style only (no copied frame)'}\n"
            f"  prompt: {prompt}\n  boxes ({len(boxes)}): "
            + ", ".join(f"({x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f})" for x0, y0, x1, y1 in boxes)
        )
        print(f"{name}: {len(boxes)} boxes -> {OUT / f'{name}.png'}")

    (OUT / "feedback_manifest.txt").write_text("\n\n".join(manifest) + "\n")
    print(f"Manifest: {OUT / 'feedback_manifest.txt'}")


if __name__ == "__main__":
    main()
