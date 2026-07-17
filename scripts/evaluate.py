from __future__ import annotations

import argparse

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--dataset", default="configs/visdrone-dataset.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = YOLO(args.weights).val(data=args.dataset)
    print({"map50_95": metrics.box.map, "map50": metrics.box.map50})


if __name__ == "__main__":
    main()
