"""Generate 20 extra cone + 20 extra pothole images in the approved style.

Uses the real photos in predictions/ as *style* references (different crops,
flips, strengths and prompts) rather than copying a frame. Labels use the
shadow-free cone detector and the water-puddle detector.
"""

import random
from pathlib import Path

import torch
from diffusers import AutoPipelineForImage2Image
from PIL import Image, ImageDraw, ImageFont

from generate_data import (
    CLASS_NAMES, IMAGE_SIZE, generate_photo, label_photo,
    load_diffusion_pipe, make_contact_sheet, yolo_line,
)
from generate_feedback_previews import road_pothole_boxes

ROOT = Path(__file__).resolve().parent
DS = ROOT / "dataset"
PV = ROOT / "preview"

CONE_CONFIGS = [
    ("vertical-shot-road-with-magnificent-mountains-blue-sky-captu_pred.jpg", 0.55, False,
     "a single orange traffic cone with white reflective stripes standing on this road in a different position, overcast daylight, realistic asphalt texture, hyperrealistic, no text, no watermark"),
    ("bg_016_pred.jpg", 0.60, False,
     "high angle downward view of a single orange traffic cone on clean asphalt road, overcast light, realistic fine aggregate texture, hyperrealistic, no text"),
    ("vertical-shot-road-with-magnificent-mountains-blue-sky-captu_pred.jpg", 0.70, True,
     "a single orange traffic cone at the side of the road, low eye level view, golden hour light, realistic asphalt texture, hyperrealistic, no text"),
    (None, 0.0, False,
     "photorealistic top down oblique photo of a single orange traffic cone on wet asphalt, overcast daylight, realistic fine aggregate texture, hyperrealistic, DSLR, no text, sharp focus"),
]

POTHOLE_CONFIGS = [
    ("Pothole-damage_pred.jpg", 0.55, False,
     "different stretch of wet country road with scattered round water-filled potholes in new positions, gloomy overcast light, dark trees, realistic asphalt texture, hyperrealistic"),
    ("Pothole-damage_pred.jpg", 0.65, True,
     "high angle looking down at a wet rural road, round puddles and potholes scattered unevenly, soft daylight, realistic asphalt, hyperrealistic"),
    ("MicrosoftTeams-image_32_pred.jpg", 0.55, False,
     "wet roadside with round water-filled potholes at different positions, overcast light, dark trees, realistic asphalt texture, hyperrealistic"),
    ("Pothole-damage_pred.jpg", 0.45, False,
     "same wet road style but evening light, many small round puddles in different places, hyperrealistic, realistic asphalt texture"),
]


def make_image(pipe, i2i, rng, configs, steps=6, size=1024):
    ref_name, strength, flip, prompt = rng.choice(configs)
    gen = torch.Generator("cpu").manual_seed(rng.randrange(1 << 31))
    if ref_name:
        ref = Image.open(ROOT / "predictions" / ref_name).convert("RGB")
        if flip:
            ref = ref.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        ref = ref.resize((size, size), Image.LANCZOS)
        photo = i2i(
            prompt=prompt, image=ref, strength=strength,
            num_inference_steps=steps, guidance_scale=0.0,
            generator=gen, width=size, height=size,
        ).images[0]
    else:
        photo, _ = generate_photo(pipe, "mps", rng, steps, 0.0, size, prompt=prompt)
    return photo.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)


def main():
    pipe, device = load_diffusion_pipe()
    from diffusers import AutoPipelineForImage2Image
    i2i = AutoPipelineForImage2Image.from_pipe(pipe)
    rng = random.Random(2026)

    for category, configs, count in (
        ("style_cone", CONE_CONFIGS, 20),
        ("style_pothole", POTHOLE_CONFIGS, 20),
    ):
        cid = CLASS_NAMES.index("traffic_cone" if "cone" in category else "pothole")
        generated, attempts = 0, 0
        while generated < count:
            attempts += 1
            if attempts > count * 10:
                raise SystemExit(f"Too many failed '{category}' generations")
            img = make_image(pipe, i2i, rng, configs)
            boxes = label_photo(img, 0.10) if cid == 0 else road_pothole_boxes(img)
            if not boxes:
                continue
            split = "train" if generated < 16 else "val"
            name = f"{category}_{generated:03d}"
            img.save(DS / "images" / split / f"{name}.png", optimize=True)
            (DS / "labels" / split / f"{name}.txt").write_text(
                "\n".join(yolo_line(b, cid) for b in boxes) + "\n"
            )
            generated += 1
            print(f"[{category} {generated:02d}/{count}] {split}: {len(boxes)} box(es)")

    # --- verify -----------------------------------------------------------
    bad, counts = [], {name: 0 for name in CLASS_NAMES}
    for split in ("train", "val"):
        for p in sorted((DS / "images" / split).glob("*.png")):
            with Image.open(p) as im:
                if im.size != (IMAGE_SIZE, IMAGE_SIZE):
                    bad.append(f"{p.name}: size {im.size}")
            lbl = DS / "labels" / split / f"{p.stem}.txt"
            if not lbl.exists():
                bad.append(f"{p.name}: missing label")
                continue
            raw = lbl.read_bytes()
            if p.stem.startswith("bg_"):
                if raw:
                    bad.append(f"{p.name}: background label not empty")
                continue
            if not raw:
                bad.append(f"{p.name}: empty label")
                continue
            for line in raw.decode().strip().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    bad.append(f"{p.name}: malformed")
                    continue
                cls = int(parts[0]); cx, cy, bw, bh = (float(v) for v in parts[1:])
                if cls not in (0, 1):
                    bad.append(f"{p.name}: class {cls}")
                    continue
                counts[CLASS_NAMES[cls]] += 1
                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                    bad.append(f"{p.name}: coords {line}")

    (DS / "data.yaml").write_text(
        f"# Road-scene object detection dataset (synthetic, photorealistic)\n"
        f"path: {DS.resolve()}\ntrain: images/train\nval: images/val\n\n"
        f"nc: {len(CLASS_NAMES)}\nnames: {CLASS_NAMES!r}\n"
    )
    make_contact_sheet(DS, PV / "contact_sheet.jpg")
    print(f"Images: {sum(len(list((DS / 'images' / s).glob('*.png'))) for s in ('train','val'))}")
    print(f"Boxes: {counts}")
    print(f"Bad: {len(bad)}")
    for b in bad:
        print(" !", b)
    if bad:
        raise SystemExit("Verification failed")


if __name__ == "__main__":
    main()
