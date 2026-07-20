import argparse
import csv
from pathlib import Path


EXPERIMENTS = {
    "TEFA-UNet full, BraTS2018": Path("TEFA_UNet_weighted_case_level") / "case_summary.csv",
    "2D nnU-Net, BraTS2018": Path("nnUNet_2d_50epochs_valbest") / "nnunet_case_summary_wttcet_valbest.csv",
    "TEFA-UNet compact, BraTS2018": Path("TEFA_UNet_1p33M_BraTS2018_case_level") / "case_summary.csv",
    "TransUNet compact, BraTS2018": Path("TransUNet_1p33M_BraTS2018_case_level") / "case_summary.csv",
    "TEFA-UNet compact, BraTS2021": Path("TEFA_UNet_1p33M_BraTS2021_case_level") / "case_summary.csv",
    "TransUNet compact, BraTS2021": Path("TransUNet_1p33M_BraTS2021_case_level") / "case_summary.csv",
    "2D nnU-Net, BraTS2021": Path("nnUNet_BraTS2021_2d_50epochs_valbest") / "nnunet_case_summary_wttcet_valbest.csv",
}


def load_summary(path):
    rows = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows[(row["region"], row["metric"])] = float(row["mean"])
    return rows


def fmt(value):
    return "%.4f" % value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-root",
        default="../experiment_data_results",
        help="Folder containing experiment result subdirectories",
    )
    parser.add_argument(
        "--output",
        default="../experiment_data_results/manuscript_metric_summary.csv",
        help="Output CSV with manuscript-ready Dice and HD95 means",
    )
    args = parser.parse_args()

    results_root = Path(args.results_root)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "experiment",
        "WT_Dice",
        "TC_Dice",
        "ET_Dice",
        "WT_HD95",
        "TC_HD95",
        "ET_HD95",
        "source_csv",
    ]
    output_rows = []
    for experiment, rel_path in EXPERIMENTS.items():
        source = results_root / rel_path
        if not source.exists():
            print("Missing: %s" % source)
            continue
        summary = load_summary(source)
        output_rows.append({
            "experiment": experiment,
            "WT_Dice": fmt(summary[("WT", "Dice")]),
            "TC_Dice": fmt(summary[("TC", "Dice")]),
            "ET_Dice": fmt(summary[("ET", "Dice")]),
            "WT_HD95": fmt(summary[("WT", "HD95")]),
            "TC_HD95": fmt(summary[("TC", "HD95")]),
            "ET_HD95": fmt(summary[("ET", "HD95")]),
            "source_csv": str(source),
        })

    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    print("Wrote %s" % output)
    for row in output_rows:
        print(
            "{experiment}: Dice {WT_Dice}/{TC_Dice}/{ET_Dice}; HD95 {WT_HD95}/{TC_HD95}/{ET_HD95}".format(**row)
        )


if __name__ == "__main__":
    main()
