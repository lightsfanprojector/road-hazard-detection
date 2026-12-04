"""Train yolo26n on the synthetic traffic-cone dataset."""

from pathlib import Path

import torch
from ultralytics import YOLO


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    root = Path(__file__).resolve().parent
    device = pick_device()
    print(f"Training on device: {device}")

    model = YOLO("yolo26n.pt")
    model.train(
        data=str(root / "dataset" / "data.yaml"),
        epochs=25,
        imgsz=640,
        device=device,
        batch=8,
        workers=0,
        project=str(root / "runs"),
        name="road_yolo26n",
        exist_ok=True,
        seed=0,
        plots=False,
        verbose=True,
    )

    best = root / "runs" / "road_yolo26n" / "weights" / "best.pt"
    print(f"\nBest weights: {best}  (exists={best.exists()})")


if __name__ == "__main__":
    main()
