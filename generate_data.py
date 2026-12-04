"""
generate_data.py
----------------
Synthesise a small but varied YOLO object-detection dataset of traffic cones.

Outputs
-------
dataset/
  images/train/*.png    (12 images, 640x640)
  images/val/*.png      ( 3 images, 640x640)
  labels/train/*.txt    (normalised YOLO boxes: cls cx cy w h)
  labels/val/*.txt
  data.yaml
preview/
  preview_*.png         (2 images with the ground-truth boxes drawn on)

Bounding boxes are derived from the exact alpha footprint of each rendered
cone sprite after rotation and compositing, so labels match the pixels.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

IMAGE_SIZE = 640
CLASS_NAMES = ["traffic_cone", "pothole"]
CLASS_ID_BY_NAME = {name: i for i, name in enumerate(CLASS_NAMES)}
CLASS_ID = 0  # traffic_cone stays at index 0 so existing labels remain valid
CLASS_NAME = CLASS_NAMES[0]

# ----------------------------------------------------------------------------
# Sprite rendering
# ----------------------------------------------------------------------------


def _cone_palette(rng: random.Random):
    """Return (body, band, base, shade) colours for one cone."""
    palette = [
        ((238, 108, 28), (245, 243, 235)),   # classic safety orange
        ((226, 88, 26), (240, 238, 230)),    # deep orange
        ((245, 132, 42), (250, 248, 240)),   # bright / new
        ((206, 82, 34), (228, 224, 214)),    # weathered, dusty
        ((232, 96, 40), (255, 176, 40)),     # orange with yellow band
    ]
    body, band = rng.choice(palette)
    base = (32, 30, 30) if rng.random() < 0.7 else (48, 44, 42)
    # random per-cone tint / wear
    k = rng.uniform(0.88, 1.08)
    body = tuple(max(0, min(255, int(c * k))) for c in body)
    return body, band, base


def make_cone_sprite(height: int, rng: random.Random):
    """Render one upright cone with a soft shadow.

    Returns (rgba_canvas, body_bbox) where body_bbox is the tight bounding box
    of the cone itself inside the canvas (the shadow is excluded).
    """
    body_col, band_col, base_col = _cone_palette(rng)

    h = float(height)
    w = h * rng.uniform(0.52, 0.62)
    pad = int(h * 0.16) + 6

    W = int(w) + 2 * pad
    H = int(h) + 2 * pad
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    cx = W / 2.0
    top_y = float(pad)
    base_h = max(3.0, h * rng.uniform(0.07, 0.11))
    base_bottom = float(pad + h)
    body_bottom = base_bottom - base_h * 0.55

    half_top = w * 0.05
    half_bot = w * 0.50
    half_base = w * 0.60

    def half_width_at(y: float) -> float:
        t = (y - top_y) / max(1e-6, body_bottom - top_y)
        t = max(0.0, min(1.0, t))
        return half_top + t * (half_bot - half_top)

    # --- body -------------------------------------------------------------
    body_poly = [
        (cx - half_top, top_y),
        (cx + half_top, top_y),
        (cx + half_bot, body_bottom),
        (cx - half_bot, body_bottom),
    ]
    d.polygon(body_poly, fill=body_col)

    # --- reflective bands -------------------------------------------------
    n_bands = 2 if rng.random() < 0.75 else 1
    band_specs = [(0.26, 0.40), (0.52, 0.66)] if n_bands == 2 else [(0.34, 0.52)]
    for t0, t1 in band_specs:
        y0 = top_y + t0 * (body_bottom - top_y)
        y1 = top_y + t1 * (body_bottom - top_y)
        hw0, hw1 = half_width_at(y0), half_width_at(y1)
        d.polygon(
            [(cx - hw0, y0), (cx + hw0, y0), (cx + hw1, y1), (cx - hw1, y1)],
            fill=band_col,
        )

    # --- vertical shading (light from the left) ---------------------------
    shade = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shade)
    hw_t, hw_b = half_width_at(top_y), half_width_at(body_bottom)
    sd.polygon(
        [
            (cx - hw_t * 0.05, top_y),
            (cx - hw_t * 0.55, top_y),
            (cx - hw_b * 0.55, body_bottom),
            (cx - hw_b * 0.02, body_bottom),
        ],
        fill=(255, 255, 255, 46),
    )
    sd.polygon(
        [
            (cx + hw_t * 0.10, top_y),
            (cx + hw_t * 1.0, top_y),
            (cx + hw_b * 1.0, body_bottom),
            (cx + hw_b * 0.05, body_bottom),
        ],
        fill=(0, 0, 0, 40),
    )
    img = Image.alpha_composite(img, shade)
    d = ImageDraw.Draw(img)

    # --- rounded apex -----------------------------------------------------
    d.ellipse(
        [cx - half_top * 1.6, top_y - half_top * 0.9,
         cx + half_top * 1.6, top_y + half_top * 0.9],
        fill=body_col,
    )

    # --- base -------------------------------------------------------------
    d.rounded_rectangle(
        [cx - half_base, body_bottom - base_h * 0.15,
         cx + half_base, base_bottom],
        radius=base_h * 0.35,
        fill=base_col,
    )
    d.rounded_rectangle(
        [cx - half_base, body_bottom - base_h * 0.15,
         cx + half_base, body_bottom + base_h * 0.10],
        radius=base_h * 0.2,
        fill=tuple(min(255, c + 25) for c in base_col),
    )

    # --- subtle surface texture on the body -------------------------------
    arr = np.array(img).astype(np.int16)
    alpha = arr[:, :, 3] > 0
    grain = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 5, arr.shape[:2])
    for c in range(3):
        arr[:, :, c] = np.where(alpha, arr[:, :, c] + grain, arr[:, :, c])
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")

    # --- small random roll -------------------------------------------------
    angle = rng.uniform(-10, 10)
    img = img.rotate(angle, resample=Image.BICUBIC, expand=True)

    # --- tight body bbox (labels must exclude the shadow) -----------------
    a = np.array(img)[:, :, 3]
    ys, xs = np.nonzero(a > 8)
    if len(xs) == 0:
        return img, (0, 0, img.width, img.height)
    body_bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    # --- soft contact shadow ---------------------------------------------
    sw = int((xs.max() - xs.min()) * 1.5) + 4
    sh = max(6, int(sw * 0.22))
    shadow = Image.new("RGBA", (sw + 40, sh + 40), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.ellipse(
        [20, 20, 20 + sw, 20 + sh],
        fill=(0, 0, 0, int(rng.uniform(90, 150))),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(sh * 0.30))

    canvas = Image.new("RGBA", (img.width + 40, img.height + 40), (0, 0, 0, 0))
    canvas.alpha_composite(shadow, (0, img.height - sh // 2))
    canvas.alpha_composite(img, (20, 20))
    body_bbox = (
        body_bbox[0] + 20,
        body_bbox[1] + 20,
        body_bbox[2] + 20,
        body_bbox[3] + 20,
    )
    return canvas, body_bbox


# ----------------------------------------------------------------------------
# Backgrounds
# ----------------------------------------------------------------------------


def _np_rng(rng: random.Random) -> np.random.Generator:
    return np.random.default_rng(rng.randrange(1 << 32))


def _noise_layer(size, rng, sigma):
    a = _np_rng(rng).normal(0, sigma, (size, size, 1)).repeat(3, axis=2)
    return a.astype(np.float32)


def _speckle(draw, rng, n, box, colors, rmax=3):
    x0, y0, x1, y1 = box
    for _ in range(n):
        x = rng.uniform(x0, x1)
        y = rng.uniform(y0, y1)
        r = rng.uniform(0.6, rmax)
        draw.ellipse([x - r, y - r, x + r, y + r],
                     fill=rng.choice(colors))


def _horizon(img, rng, sky_col, ground_line):
    """Paint a soft out-of-focus horizon band across the top."""
    d = ImageDraw.Draw(img, "RGBA")
    for i in range(ground_line):
        t = i / max(1, ground_line)
        c = tuple(int(sky_col[j] * (0.75 + 0.25 * t)) for j in range(3))
        d.line([(0, i), (img.width, i)], fill=c)
    band = img.crop((0, 0, img.width, ground_line)).filter(
        ImageFilter.GaussianBlur(rng.uniform(2.0, 6.0))
    )
    img.paste(band, (0, 0))


def bg_asphalt(rng):
    base = np.array([66, 68, 72], dtype=np.float32)
    arr = base + _noise_layer(IMAGE_SIZE, rng, 6)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")

    # patches / repairs
    for _ in range(rng.randint(2, 5)):
        x, y = rng.uniform(0, 640), rng.uniform(0, 640)
        w, h = rng.uniform(60, 240), rng.uniform(40, 160)
        g = rng.randint(48, 88)
        d.ellipse([x, y, x + w, y + h], fill=(g, g, g + 3, 90))
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    d = ImageDraw.Draw(img, "RGBA")

    # cracks
    for _ in range(rng.randint(2, 4)):
        pts, x, y = [], rng.uniform(0, 640), rng.uniform(0, 640)
        for _ in range(rng.randint(4, 9)):
            x += rng.uniform(-40, 40)
            y += rng.uniform(-40, 40)
            pts.append((x, y))
        d.line(pts, fill=(38, 38, 40, 150), width=rng.randint(1, 2))
    _speckle(d, rng, 900, (0, 0, 640, 640), [(90, 90, 92), (50, 50, 52)], 2.0)

    # lane markings
    if rng.random() < 0.7:
        horiz = rng.random() < 0.5
        col = (215, 210, 190, rng.randint(150, 225))
        if horiz:
            y = rng.uniform(120, 560)
            x = 0
            while x < 640:
                d.rectangle([x, y, x + rng.uniform(40, 90), y + rng.uniform(6, 12)], fill=col)
                x += rng.uniform(90, 150)
        else:
            x = rng.uniform(120, 560)
            y = 0
            while y < 640:
                d.rectangle([x, y, x + rng.uniform(6, 12), y + rng.uniform(40, 90)], fill=col)
                y += rng.uniform(90, 150)
        img = img.filter(ImageFilter.GaussianBlur(0.4))
        d = ImageDraw.Draw(img, "RGBA")

    return img


def bg_parking(rng):
    g = rng.randint(120, 155)
    arr = np.array([g, g, g - 3], dtype=np.float32) + _noise_layer(IMAGE_SIZE, rng, 4)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")

    # expansion joints
    for _ in range(rng.randint(2, 4)):
        if rng.random() < 0.5:
            y = rng.uniform(0, 640)
            d.line([(0, y), (640, y)], fill=(95, 95, 93, 160), width=2)
        else:
            x = rng.uniform(0, 640)
            d.line([(x, 0), (x, 640)], fill=(95, 95, 93, 160), width=2)

    # parking stall lines
    for _ in range(rng.randint(1, 3)):
        x = rng.uniform(60, 520)
        y0 = rng.uniform(0, 200)
        d.line([(x, y0), (x + rng.uniform(-20, 20), y0 + rng.uniform(260, 420))],
               fill=(225, 222, 205, 200), width=rng.randint(5, 9))

    # oil stains
    for _ in range(rng.randint(2, 5)):
        x, y = rng.uniform(0, 640), rng.uniform(0, 640)
        r = rng.uniform(15, 70)
        d.ellipse([x - r, y - r * 0.6, x + r, y + r * 0.6],
                  fill=(55, 52, 50, rng.randint(40, 90)))
    img = img.filter(ImageFilter.GaussianBlur(1.2))
    d = ImageDraw.Draw(img, "RGBA")
    _speckle(d, rng, 700, (0, 0, 640, 640), [(110, 110, 108), (170, 170, 168)], 1.6)
    return img


def bg_grass(rng):
    base = np.array(
        [rng.randint(58, 92), rng.randint(86, 120), rng.randint(42, 66)],
        dtype=np.float32,
    )
    arr = base + _noise_layer(IMAGE_SIZE, rng, 10)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    for _ in range(5000):
        x, y = rng.uniform(0, 640), rng.uniform(0, 640)
        c = (rng.randint(40, 110), rng.randint(90, 165), rng.randint(30, 80), 200)
        d.line([(x, y), (x + rng.uniform(-2, 2), y - rng.uniform(3, 9))], fill=c, width=1)
    # dirt patches
    for _ in range(rng.randint(2, 4)):
        x, y = rng.uniform(0, 640), rng.uniform(0, 640)
        w, h = rng.uniform(50, 170), rng.uniform(30, 110)
        d.ellipse([x, y, x + w, y + h], fill=(120, 100, 70, 110))
    img = img.filter(ImageFilter.GaussianBlur(0.7))
    return img


def bg_gravel(rng):
    g = rng.randint(96, 130)
    arr = np.array([g, g - 4, g - 12], dtype=np.float32) + _noise_layer(IMAGE_SIZE, rng, 9)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    for _ in range(4000):
        x, y = rng.uniform(0, 640), rng.uniform(0, 640)
        r = rng.uniform(0.7, 3.2)
        v = rng.randint(70, 185)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(v, v - 4, v - 10, 220))
    return img.filter(ImageFilter.GaussianBlur(0.4))


def bg_warehouse(rng):
    g = rng.randint(62, 88)
    arr = np.array([g, g, g + 2], dtype=np.float32) + _noise_layer(IMAGE_SIZE, rng, 5)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    # floor seams
    for _ in range(rng.randint(2, 4)):
        y = rng.uniform(0, 640)
        d.line([(0, y), (640, y)], fill=(45, 45, 47, 170), width=2)
    # yellow safety line
    if rng.random() < 0.8:
        y = rng.uniform(80, 560)
        d.rectangle([0, y, 640, y + rng.uniform(7, 13)],
                    fill=(196, 162, 38, rng.randint(170, 230)))
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    return img


BACKGROUNDS = [bg_asphalt, bg_parking, bg_grass, bg_gravel, bg_warehouse]
OUTDOOR = {bg_asphalt, bg_grass, bg_gravel}


def make_background(rng: random.Random):
    fn = rng.choice(BACKGROUNDS)
    img = fn(rng)
    horizon = None
    if fn in OUTDOOR and rng.random() < 0.75:
        horizon = rng.randint(70, 190)
        sky = rng.choice([(150, 175, 205), (185, 190, 196), (120, 150, 190), (210, 200, 180)])
        _horizon(img, rng, sky, horizon)
    return img, horizon


# ----------------------------------------------------------------------------
# Scene composition
# ----------------------------------------------------------------------------


def iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union


def place_cone(scene, rng, horizon, taken, max_iou=0.12):
    """Try to drop one cone into the scene. Returns bbox or None."""
    for _ in range(80):
        if horizon is not None:
            base_y = rng.uniform(horizon + 55, 615)
            depth = (base_y - horizon) / (640 - horizon)
            h = int(70 + depth * rng.uniform(120, 300))
        else:
            base_y = rng.uniform(110, 615)
            h = rng.randint(90, 320)
        h = max(55, min(360, h))

        sprite, rel = make_cone_sprite(h, rng)
        sw, sh = sprite.size
        # keep the whole sprite (and its shadow) inside the frame
        x = rng.uniform(2, max(3, IMAGE_SIZE - sw - 2))
        y = base_y - rel[3]
        y = max(0, min(IMAGE_SIZE - sh, y))
        x, y = int(x), int(y)

        bb = (x + rel[0], y + rel[1], x + rel[2], y + rel[3])
        if bb[0] < 0 or bb[1] < 0 or bb[2] > IMAGE_SIZE or bb[3] > IMAGE_SIZE:
            continue
        if any(iou(bb, t) > max_iou for t in taken):
            continue

        scene.alpha_composite(sprite, (x, y))
        taken.append(bb)
        return bb
    return None


def apply_lighting(img: Image.Image, rng: random.Random) -> Image.Image:
    arr = np.asarray(img.convert("RGB")).astype(np.float32)

    # colour temperature / exposure
    gain = np.array([rng.uniform(0.90, 1.10), rng.uniform(0.95, 1.05), rng.uniform(0.88, 1.12)])
    arr *= gain
    arr = arr * rng.uniform(0.82, 1.15) + rng.uniform(-12, 16)

    # directional light falloff (sun / lamp)
    yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE].astype(np.float32)
    cx, cy = rng.uniform(0, 640), rng.uniform(0, 640)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / 900.0
    light = 1.0 + rng.uniform(0.10, 0.35) * np.exp(-dist ** 2 * 2.0)
    arr *= light[:, :, None]

    # vignette
    d = np.sqrt((xx - 320) ** 2 + (yy - 320) ** 2) / 452.0
    arr *= (1.0 - rng.uniform(0.08, 0.28) * d ** 2)[:, :, None]

    # sensor noise
    arr += np.random.default_rng(rng.randrange(1 << 30)).normal(
        0, rng.uniform(1.5, 7.0), arr.shape
    )
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    # occasional focus / motion softness
    r = rng.random()
    if r < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    elif r < 0.35:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(1.0, 1.6)))
    return img


def build_image(rng: random.Random):
    bg, horizon = make_background(rng)
    scene = bg.convert("RGBA")
    n = rng.choices([1, 2, 3, 4], weights=[3, 5, 4, 2])[0]
    boxes = []
    for _ in range(n):
        bb = place_cone(scene, rng, horizon, boxes)
        if bb is None and not boxes:
            # guarantee at least one object
            for _ in range(5):
                bb = place_cone(scene, rng, None, boxes, max_iou=0.6)
                if bb:
                    break
    img = apply_lighting(scene.convert("RGB"), rng)
    return img, boxes


# ----------------------------------------------------------------------------
# Dataset writing
# ----------------------------------------------------------------------------


def yolo_line(bb, class_id: int = 0):
    x0, y0, x1, y1 = bb
    cx = ((x0 + x1) / 2.0) / IMAGE_SIZE
    cy = ((y0 + y1) / 2.0) / IMAGE_SIZE
    w = (x1 - x0) / IMAGE_SIZE
    h = (y1 - y0) / IMAGE_SIZE
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def draw_preview(img: Image.Image, boxes, path: Path):
    out = img.copy()
    d = ImageDraw.Draw(out)
    for bb in boxes:
        d.rectangle(bb, outline=(0, 255, 80), width=3)
        x0, y0 = bb[0], bb[1]
        label = CLASS_NAME
        tw = d.textlength(label)
        d.rectangle([x0, max(0, y0 - 16), x0 + tw + 8, max(0, y0 - 16) + 16],
                    fill=(0, 255, 80))
        d.text((x0 + 4, max(0, y0 - 15)), label, fill=(0, 0, 0))
    out.save(path)


# ---------------------------------------------------------------------------
# Photorealistic diffusion backend (SDXL-Turbo) + automatic labelling
# ---------------------------------------------------------------------------

SDXL_TURBO_ID = "stabilityai/sdxl-turbo"

# Negative prompt: only applied when classifier-free guidance is enabled
# (guidance_scale > 1.0). SDXL-Turbo is distilled for guidance 0, so with the
# default settings this string is recorded but has no effect.
NEGATIVE_PROMPT = (
    "cartoon, anime, illustration, 3d render, CGI, stylized, painting, drawing, "
    "cel shaded, low quality, blurry, text, watermark, logo, deformed cone, "
    "duplicate cones, floating cone"
)

PHOTO_ANGLES = [
    "raw candid street-level photograph",
    "raw dashcam photo",
    "handheld smartphone photo",
    "eye-level DSLR photo",
    "low-angle photo from a passing car",
    "telephoto press photo",
]

PHOTO_STYLES = [
    "overcast daylight, realistic asphalt texture, soft natural shadows, dirt and scuff marks",
    "harsh midday sun, hard shadows, dusty worn cone, realistic road surface",
    "wet pavement after rain, reflections, muted overcast light, road spray",
    "golden hour side light, long shadows, gritty asphalt",
    "flat grey light, true-to-life colours, cracked asphalt, documentary style",
]

PHOTO_SCENES = [
    "on an urban city street with blurred parked cars",
    "at a highway lane closure with orange barrels",
    "at a road construction site with barriers and an excavator",
    "in an empty parking lot with faded white lines",
    "on a residential street with a storm drain",
    "on a gravel roadside shoulder with a guardrail",
    "at a downtown intersection with a zebra crossing",
    "on a wet industrial loading dock with pallets",
    "in a narrow city alley with brick walls and puddles",
    "on a suburban road at dusk with street lights",
]


def _configure_ssl() -> None:
    """Make HTTPS work on machines with a TLS-intercepting proxy."""
    try:
        import certifi

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
    except ImportError:
        pass


def build_photo_prompt(rng: random.Random) -> str:
    # Keep under ~77 CLIP tokens; subject first so truncation never drops it.
    return (
        f"{rng.choice(PHOTO_ANGLES)} of a single orange traffic cone with white "
        f"reflective stripes {rng.choice(PHOTO_SCENES)}, {rng.choice(PHOTO_STYLES)}, "
        "photorealistic, sharp focus"
    )


def load_diffusion_pipe():
    _configure_ssl()
    import torch
    from diffusers import AutoPipelineForText2Image

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    kwargs = {"torch_dtype": dtype}
    if dtype == torch.float16:
        kwargs["variant"] = "fp16"
    print(f"Loading {SDXL_TURBO_ID} on {device} (first run downloads ~7 GB) ...")
    pipe = AutoPipelineForText2Image.from_pretrained(SDXL_TURBO_ID, **kwargs)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe, device


def generate_photo(pipe, device, rng, steps, guidance, size, prompt=None):
    import torch

    if prompt is None:
        prompt = build_photo_prompt(rng)
    generator = torch.Generator("cpu").manual_seed(rng.randrange(1 << 31))
    kwargs = dict(
        prompt=prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        width=size,
        height=size,
        generator=generator,
    )
    if guidance > 1.0:
        kwargs["negative_prompt"] = NEGATIVE_PROMPT
    return pipe(**kwargs).images[0], prompt


# --- prompts for the additional classes -----------------------------------

POTHOLE_TYPES = [
    "a large deep pothole with jagged edges in smooth asphalt",
    "two deep potholes in a damaged road",
    "a deep pothole in the middle of an asphalt lane",
    "a wide pothole with broken asphalt and gravel around it",
    "deep pavement cracks and a damaged asphalt patch",
]
POTHOLE_SCENES = [
    "in the centre of a city street",
    "on a quiet residential road",
    "on a highway lane",
    "in an empty parking lot",
    "on a construction access road",
]
BACKGROUND_SCENES = [
    "an empty clean asphalt city street with lane markings",
    "an empty highway with smooth new pavement",
    "a quiet intersection with intact road surface",
    "a clean construction area with smooth gravel and no equipment",
    "an empty parking lot with flat clean asphalt",
    "a suburban road with undamaged asphalt",
]


def build_task_prompt(task: str, rng: random.Random) -> str:
    """Prompt for potholes or clean negative backgrounds."""
    angle = rng.choice(PHOTO_ANGLES)
    style = rng.choice(PHOTO_STYLES)
    if task == "pothole":
        return (
            f"{angle} of {rng.choice(POTHOLE_TYPES)} {rng.choice(POTHOLE_SCENES)}, "
            f"{style}, photorealistic, sharp focus"
        )
    if task == "background":
        return (
            f"{angle} of {rng.choice(BACKGROUND_SCENES)}, {style}, "
            "clean intact road, no cones, no signs, no potholes, no damage, "
            "photorealistic, sharp focus"
        )
    return build_photo_prompt(rng)


# --- automatic labelling ---------------------------------------------------

_WORLD_MODELS = {}


def get_world_model(classes=("traffic cone",)):
    """Cache one YOLO-World model per open-vocabulary class set."""
    key = tuple(classes)
    if key not in _WORLD_MODELS:
        _configure_ssl()
        from ultralytics import YOLO

        model = YOLO("yolov8s-worldv2.pt")
        model.set_classes(list(classes))
        _WORLD_MODELS[key] = model
    return _WORLD_MODELS[key]


def orange_mask(img: Image.Image):
    import cv2

    hsv = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([0, 80, 60]), np.array([28, 255, 255]))
    mask |= cv2.inRange(hsv, np.array([160, 80, 60]), np.array([180, 255, 255]))
    # bridge the white reflective bands so each cone is one blob
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 21))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask


def orange_fraction(mask, box) -> float:
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    sub = mask[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    return float((sub > 0).mean()) if sub.size else 0.0


def color_boxes(img: Image.Image):
    import cv2

    mask = orange_mask(img)
    h, w = mask.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < 0.0015 * w * h or area > 0.55 * w * h:
            continue
        if bh < 1.1 * bw:  # cones are clearly taller than wide
            continue
        out.append((x, y, x + bw, y + bh, area / (w * h)))
    return out


def shadow_free_cone_boxes(img: Image.Image):
    """Locate cones from their vivid orange pixels only, excluding shadows.

    YOLO-World boxes often include the dark contact shadow; segmenting the
    orange PVC body (and merging small stripe fragments) gives tighter labels.
    """
    import cv2

    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([0, 190, 110]), np.array([25, 255, 255]))
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 21))
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)

    raw = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        frac = area / (w * h)
        if frac < 0.002 or not (0.45 <= bh / max(1, bw) <= 3.5):
            continue
        if area / max(1, bw * bh) < 0.25:
            continue
        raw.append([float(x), float(y), float(x + bw), float(y + bh), frac])

    merged = []
    for b in sorted(raw, key=lambda z: z[1]):
        for k in merged:
            ox = min(b[2], k[2]) - max(b[0], k[0])
            gap = max(0, max(b[1], k[1]) - min(b[3], k[3]))
            if (ox > 0.5 * min(b[2] - b[0], k[2] - k[0]) and gap <= 45
                    and min(b[4], k[4]) < 0.006):
                k[0], k[1] = min(k[0], b[0]), min(k[1], b[1])
                k[2], k[3] = max(k[2], b[2]), max(k[3], b[3])
                k[4] = max(k[4], b[4])
                break
        else:
            merged.append(b[:])

    boxes = []
    for x0, y0, x1, y1, _ in merged:
        pw, ph = x1 - x0, y1 - y0
        boxes.append((
            max(0.0, x0 - 0.01 * pw), max(0.0, y0 - 0.01 * ph),
            min(float(w), x1 + 0.01 * pw), min(float(h), y1 + 0.04 * ph),
        ))
    return boxes


def _nms(boxes, thresh: float = 0.35):
    boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    keep = []
    for b in boxes:
        if all(iou(b, k) <= thresh for k in keep):
            keep.append(b)
    return keep


def label_photo(img: Image.Image, conf: float = 0.10):
    """Return cone boxes found by YOLO-World, validated with an orange mask.

    Colour segmentation is only used as a fallback when the detector finds
    nothing, so orange-ish scenery does not become false-positive labels.
    """
    # Prefer the shadow-free orange-body boxes when cones are clearly visible.
    segmented = shadow_free_cone_boxes(img)
    if segmented:
        return segmented

    mask = orange_mask(img)
    result = get_world_model().predict(img, conf=conf, imgsz=640, verbose=False)[0]

    boxes = []
    for b in result.boxes:
        box = tuple(float(v) for v in b.xyxy[0].tolist())
        if orange_fraction(mask, box) < 0.10:
            continue
        boxes.append(box)

    if not boxes:
        blobs = sorted(color_boxes(img), key=lambda b: b[4], reverse=True)
        for x0, y0, x1, y1, area_frac in blobs:
            if area_frac < 0.010:
                continue
            boxes.append((float(x0), float(y0), float(x1), float(y1)))
            break  # at most one fallback box

    boxes = _nms(boxes)

    # clip to the frame and drop degenerate boxes
    clean = []
    for x0, y0, x1, y1 in boxes:
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(IMAGE_SIZE), x1), min(float(IMAGE_SIZE), y1)
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            clean.append((x0, y0, x1, y1))
    return clean


def pothole_dark_boxes(img: Image.Image):
    """Find dark holes / damaged patches that contrast with surrounding tarmac."""
    import cv2

    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    threshold = min(105.0, float(np.percentile(blur, 12)))
    mask = ((blur < threshold).astype(np.uint8)) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)

    boxes = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        frac = area / (w * h)
        if frac < 0.004 or frac > 0.40:
            continue
        if not (0.12 <= bh / max(1, bw) <= 6.0):
            continue
        if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
            continue
        boxes.append((float(x), float(y), float(x + bw), float(y + bh)))
    return _nms(boxes, 0.30)


def has_foreground_objects(img: Image.Image, conf: float = 0.15) -> bool:
    """Reject negative images that accidentally contain a target object."""
    return bool(label_photo(img, conf=conf) or pothole_dark_boxes(img))


def make_contact_sheet(ds: Path, path: Path, cols: int = 10, thumb: int = 200):
    """Grid of every image with its labels, for quick QA."""
    items = []
    for split in ("train", "val"):
        for p in sorted((ds / "images" / split).glob("*.png")):
            items.append((split, p))
    if not items:
        return
    rows = math.ceil(len(items) / cols)
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), (20, 20, 20))
    for i, (split, p) in enumerate(items):
        img = Image.open(p).convert("RGB").resize((thumb, thumb))
        lbl = ds / "labels" / split / f"{p.stem}.txt"
        d = ImageDraw.Draw(img)
        if lbl.exists():
            colors = [(0, 255, 80), (255, 80, 80)]
            for line in lbl.read_text().splitlines():
                cid, cx, cy, w, h = line.split()
                cid = int(cid)
                cx, cy, w, h = (float(v) * thumb for v in (cx, cy, w, h))
                d.rectangle(
                    [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                    outline=colors[cid] if cid < len(colors) else (255, 255, 255),
                    width=2,
                )
        sheet.paste(img, ((i % cols) * thumb, (i // cols) * thumb))
    sheet.save(path, quality=90)


def _handle_existing_dataset(ds: Path, root: Path, no_backup: bool):
    if not ds.exists() or not any((ds / "images").glob("*/*.png")):
        return
    if no_backup:
        shutil.rmtree(ds)
        print(f"Deleted old dataset at {ds}")
        return
    backup = root / "dataset_backup"
    if backup.exists():
        shutil.rmtree(backup)
    shutil.move(str(ds), str(backup))
    print(f"Backed up old dataset to {backup}")


def main():
    ap = argparse.ArgumentParser(description="Generate a photorealistic YOLO road-scene dataset.")
    ap.add_argument("--backend", choices=["diffusion", "procedural"], default="diffusion",
                    help="diffusion = photorealistic SDXL-Turbo, procedural = PIL renderer")
    ap.add_argument("--tasks", default="cone",
                    help="comma list of: cone,pothole,background")
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--preview", default="preview")
    ap.add_argument("--train", type=int, default=40, help="cone train count")
    ap.add_argument("--val", type=int, default=10, help="cone val count")
    ap.add_argument("--n-pothole", type=int, default=50)
    ap.add_argument("--n-bg", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--clean", action="store_true",
                    help="replace an existing dataset (moved to dataset_backup/)")
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--guidance", type=float, default=0.0)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.10)
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    valid = {"cone", "pothole", "background"}
    if not tasks or any(t not in valid for t in tasks):
        raise SystemExit(f"--tasks must be a subset of {sorted(valid)}")

    root = Path(__file__).resolve().parent
    ds = root / args.out
    pv = root / args.preview

    if args.clean:
        _handle_existing_dataset(ds, root, args.no_backup)

    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (ds / sub).mkdir(parents=True, exist_ok=True)
    pv.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    counts = {
        "cone": (args.train, args.val, "cone_", CLASS_ID_BY_NAME["traffic_cone"]),
        "pothole": (int(args.n_pothole * 0.8), args.n_pothole - int(args.n_pothole * 0.8),
                    "pothole_", CLASS_ID_BY_NAME["pothole"]),
        "background": (int(args.n_bg * 0.8), args.n_bg - int(args.n_bg * 0.8),
                       "bg_", None),
    }

    pipe = device = None
    if any(t != "cone" or args.backend == "diffusion" for t in tasks):
        if args.backend != "diffusion":
            raise SystemExit("New classes require --backend diffusion")
        pipe, device = load_diffusion_pipe()
        get_world_model()  # cone labeller

    previews_saved = 0
    for task in tasks:
        n_train, n_val, prefix, cls = counts[task]
        total = n_train + n_val
        generated = 0
        attempts = 0
        while generated < total:
            attempts += 1
            if attempts > max(50, total * 8):
                raise SystemExit(f"Too many failed '{task}' generations; try another --seed.")

            if args.backend == "diffusion":
                prompt = build_task_prompt(task, rng)
                photo, _ = generate_photo(
                    pipe, device, rng, args.steps, args.guidance, args.size, prompt=prompt
                )
                img = photo.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
            else:
                img, boxes = build_image(rng)

            if task == "cone":
                if args.backend == "diffusion":
                    boxes = label_photo(img, conf=args.conf)
            elif task == "pothole":
                boxes = pothole_dark_boxes(img)
            else:  # background: must contain none of the target classes
                if has_foreground_objects(img, conf=0.15):
                    print(f"  skip background: target object detected (attempt {attempts})")
                    continue
                boxes = []

            if task != "background" and not boxes:
                print(f"  skip {task}: no object detected (attempt {attempts})")
                continue

            split = "train" if generated < n_train else "val"
            name = f"{prefix}{generated:03d}"
            img.save(ds / "images" / split / f"{name}.png", optimize=True)
            lines = [] if cls is None else [yolo_line(b, cls) for b in boxes]
            (ds / "labels" / split / f"{name}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else "")
            )

            if previews_saved < 2 and task != "background":
                draw_preview(img, boxes, pv / f"preview_{name}.png")
                previews_saved += 1

            generated += 1
            print(f"[{task:10s} {generated:02d}/{total}] {split:5s} {name}: "
                  f"{len(boxes)} box(es)")

    # --- verification -----------------------------------------------------
    bad = []
    per_class = {name: 0 for name in CLASS_NAMES}
    n_images = {"train": 0, "val": 0}
    for split in ("train", "val"):
        for p in sorted((ds / "images" / split).glob("*.png")):
            n_images[split] += 1
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    if im.size != (IMAGE_SIZE, IMAGE_SIZE):
                        bad.append(f"{p.name}: size {im.size}")
            except Exception as exc:  # noqa: BLE001
                bad.append(f"{p.name}: {exc}")

            lbl = ds / "labels" / split / f"{p.stem}.txt"
            if not lbl.exists():
                bad.append(f"{p.name}: missing label")
                continue
            raw = lbl.read_bytes()
            if p.stem.startswith("bg_"):
                if len(raw) != 0:
                    bad.append(f"{p.name}: background label must be 0 bytes")
                continue
            if len(raw) == 0:
                bad.append(f"{p.name}: empty label for a labelled image")
                continue
            for line in raw.decode().strip().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    bad.append(f"{p.name}: malformed line '{line}'")
                    continue
                cid = int(parts[0])
                cx, cy, bw, bh = (float(v) for v in parts[1:])
                if cid < 0 or cid >= len(CLASS_NAMES):
                    bad.append(f"{p.name}: class {cid} out of range")
                    continue
                per_class[CLASS_NAMES[cid]] += 1
                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                    bad.append(f"{p.name}: invalid coordinates '{line}'")
                elif (cx - bw / 2 < -1e-6 or cx + bw / 2 > 1 + 1e-6 or
                      cy - bh / 2 < -1e-6 or cy + bh / 2 > 1 + 1e-6):
                    bad.append(f"{p.name}: box outside image '{line}'")

    yaml = f"""# Road-scene object detection dataset (synthetic, photorealistic)
path: {ds.resolve()}
train: images/train
val: images/val

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES!r}
"""
    (ds / "data.yaml").write_text(yaml)
    make_contact_sheet(ds, pv / "contact_sheet.jpg")

    print(f"\nDataset root : {ds}")
    print(f"Images       : train={n_images['train']}, val={n_images['val']}, "
          f"total={sum(n_images.values())}")
    print(f"Boxes        : {per_class}")
    print(f"Corrupt/bad  : {len(bad)}")
    for msg in bad:
        print(f"  ! {msg}")
    print(f"data.yaml    : {ds / 'data.yaml'}")
    print(f"Previews     : {pv / 'contact_sheet.jpg'}")

    if bad:
        raise SystemExit("Dataset verification failed.")


if __name__ == "__main__":
    main()
