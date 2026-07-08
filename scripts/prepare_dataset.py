from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare aligned FER dataset metadata.")
    parser.add_argument("--raw-root", required=True, help="Raw image dataset root.")
    parser.add_argument("--output-root", required=True, help="Output root for aligned images and CSV files.")
    parser.add_argument("--input-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO:
    # 1. Load raw images and raw labels.
    # 2. Detect face and landmarks with the same policy as frontend MediaPipe.
    # 3. Align face by eyes.
    # 4. Crop with padding and resize.
    # 5. Save processed images.
    # 6. Write train.csv / val.csv with columns: relative_path,label
    print(f"Dataset preparation skeleton. raw_root={args.raw_root}, output_root={args.output_root}")


if __name__ == "__main__":
    main()
