import argparse
import csv
import math
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage


REGIONS = {
    "WT": (1, 2, 3),
    "TC": (1, 3),
    "ET": (3,),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True, help="Folder containing nnU-Net validation predictions")
    parser.add_argument("--label-dir", required=True, help="Folder containing nnU-Net labelsTr files")
    parser.add_argument("--output-dir", required=True, help="Folder for case_metrics and case_summary CSV files")
    parser.add_argument("--suffix", default="", help="Optional suffix for output file names")
    return parser.parse_args()


def case_name(path):
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    return path.stem


def read_seg(path):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.uint8)


def binary_dice(pred, target):
    pred = pred.astype(bool)
    target = target.astype(bool)
    denom = pred.sum() + target.sum()
    if denom == 0:
        return 1.0
    return 2.0 * np.logical_and(pred, target).sum() / denom


def hd95_numpy(pred, target):
    pred = pred.astype(bool)
    target = target.astype(bool)
    if not pred.any() and not target.any():
        return 0.0
    if not pred.any() or not target.any():
        return np.nan
    structure = ndimage.generate_binary_structure(pred.ndim, 1)
    pred_surface = np.logical_xor(
        pred, ndimage.binary_erosion(pred, structure=structure, border_value=0)
    )
    target_surface = np.logical_xor(
        target, ndimage.binary_erosion(target, structure=structure, border_value=0)
    )
    pred_distance = ndimage.distance_transform_edt(~pred_surface)
    target_distance = ndimage.distance_transform_edt(~target_surface)
    distances = np.concatenate([
        target_distance[pred_surface],
        pred_distance[target_surface],
    ])
    return float(np.percentile(distances, 95))


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan, np.nan, np.nan, 0
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if values.size > 1 else 0.0
    ci = 1.96 * sd / math.sqrt(values.size) if values.size > 1 else 0.0
    return mean, sd, mean - ci, mean + ci, int(values.size)


def main():
    args = parse_args()
    pred_dir = Path(args.pred_dir)
    label_dir = Path(args.label_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_paths = sorted(pred_dir.glob("*.nii.gz"))
    if not pred_paths:
        raise RuntimeError("No predictions found in %s" % pred_dir)

    dice_values = {name: [] for name in REGIONS}
    hd95_values = {name: [] for name in REGIONS}
    case_rows = []
    for pred_path in pred_paths:
        cid = case_name(pred_path)
        label_path = label_dir / ("%s.nii.gz" % cid)
        if not label_path.exists():
            raise FileNotFoundError("Missing label for %s: %s" % (cid, label_path))
        pred = read_seg(pred_path)
        target = read_seg(label_path)
        row = {"case": cid}
        for region_name, labels in REGIONS.items():
            pred_region = np.isin(pred, labels)
            target_region = np.isin(target, labels)
            row["%s_Dice" % region_name] = binary_dice(pred_region, target_region)
            row["%s_HD95" % region_name] = hd95_numpy(pred_region, target_region)
            dice_values[region_name].append(row["%s_Dice" % region_name])
            hd95_values[region_name].append(row["%s_HD95" % region_name])
        case_rows.append(row)

    suffix = args.suffix
    case_csv = output_dir / ("nnunet_case_metrics_wttcet%s.csv" % suffix)
    summary_csv = output_dir / ("nnunet_case_summary_wttcet%s.csv" % suffix)
    case_fields = ["case", "WT_Dice", "TC_Dice", "ET_Dice", "WT_HD95", "TC_HD95", "ET_HD95"]
    with open(case_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=case_fields)
        writer.writeheader()
        writer.writerows(case_rows)

    summary_rows = []
    for metric_name, values_by_region in (("Dice", dice_values), ("HD95", hd95_values)):
        for region_name in REGIONS:
            mean, sd, ci_low, ci_high, count = summarize(values_by_region[region_name])
            summary_rows.append({
                "region": region_name,
                "metric": metric_name,
                "mean": mean,
                "sd": sd,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "n": count,
            })
            print("%s %s: %.6f +/- %.6f (95%% CI %.6f-%.6f), n=%d" % (
                region_name, metric_name, mean, sd, ci_low, ci_high, count
            ))

    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["region", "metric", "mean", "sd", "ci_low", "ci_high", "n"])
        writer.writeheader()
        writer.writerows(summary_rows)
    print("Saved case metrics to %s" % case_csv)
    print("Saved summary metrics to %s" % summary_csv)


if __name__ == "__main__":
    main()
