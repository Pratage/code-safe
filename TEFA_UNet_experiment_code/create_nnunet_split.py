import argparse
import json
from pathlib import Path

from sklearn.model_selection import train_test_split


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-dir", required=True, help="nnU-Net labelsTr folder")
    parser.add_argument("--output", required=True, help="Path to splits_final.json")
    parser.add_argument("--val-ratio", default=0.2, type=float)
    parser.add_argument("--seed", default=41, type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    labels_dir = Path(args.labels_dir)
    cases = sorted([p.name[:-7] for p in labels_dir.glob("*.nii.gz")])
    if not cases:
        raise RuntimeError("No labels found in %s" % labels_dir)
    train_cases, val_cases = train_test_split(
        cases, test_size=args.val_ratio, random_state=args.seed
    )
    split = [{
        "train": sorted(train_cases),
        "val": sorted(val_cases),
    }]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)
    print("train_cases=%d val_cases=%d output=%s" % (
        len(train_cases), len(val_cases), output
    ))


if __name__ == "__main__":
    main()
