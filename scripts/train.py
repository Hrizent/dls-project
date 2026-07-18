from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["fast", "accurate", "extreme"],
        required=True,
    )
    parser.add_argument(
        "--dataset",
        default="configs/visdrone-dataset.yaml",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", default="runs")
    return parser.parse_args()


def resolve_base_model(model_name: str) -> str:
    if model_name == "fast":
        return "yolo11n.pt"
    if model_name == "accurate":
        return "yolo11s.pt"
    return "yolo11m.pt"


def resolve_run_name(model_name: str) -> str:
    if model_name == "fast":
        return "visdrone-fast"
    if model_name == "accurate":
        return "visdrone-accurate"
    return "visdrone-extreme"


def main() -> None:
    args = parse_args()
    model = YOLO(resolve_base_model(args.model))
    model.train(
        data=args.dataset,
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=args.project,
        name=resolve_run_name(args.model),
    )
    best_path = (
        Path(args.project) / resolve_run_name(args.model) / "weights" / "best.pt"
    )
    print(best_path)


if __name__ == "__main__":
    main()
