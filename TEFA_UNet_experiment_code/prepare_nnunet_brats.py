import argparse
import json
import os
import shutil
from pathlib import Path

import SimpleITK as sitk


CHANNELS = {
    "0": "FLAIR",
    "1": "T1",
    "2": "T1ce",
    "3": "T2",
}
MODALITY_SUFFIX = {
    "0000": "flair",
    "0001": "t1",
    "0002": "t1ce",
    "0003": "t2",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True, help="Folder containing BraTS case folders")
    parser.add_argument("--output-root", required=True, help="nnUNet raw root folder")
    parser.add_argument("--dataset-id", default=502, type=int)
    parser.add_argument("--dataset-name", default="BraTS2021Internal")
    parser.add_argument("--copy-mode", default="copy", choices=["copy", "hardlink"])
    return parser.parse_args()


def find_file(case_dir, suffix):
    patterns = ("*_%s.nii.gz" % suffix, "*-%s.nii.gz" % suffix)
    for pattern in patterns:
        matches = sorted(case_dir.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError("Missing %s in %s" % (suffix, case_dir))


def copy_or_link(src, dst, mode):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def write_consecutive_segmentation(src, dst):
    image = sitk.ReadImage(str(src))
    arr = sitk.GetArrayFromImage(image)
    arr[arr == 4] = 3
    out = sitk.GetImageFromArray(arr.astype("uint8"))
    out.CopyInformation(image)
    sitk.WriteImage(out, str(dst))


def main():
    args = parse_args()
    input_root = Path(args.input_root)
    dataset_dir = Path(args.output_root) / ("Dataset%03d_%s" % (args.dataset_id, args.dataset_name))
    images_tr = dataset_dir / "imagesTr"
    labels_tr = dataset_dir / "labelsTr"
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)

    case_dirs = sorted([p for p in input_root.iterdir() if p.is_dir()])
    if not case_dirs:
        raise RuntimeError("No case folders found in %s" % input_root)

    training_entries = []
    for case_dir in case_dirs:
        case_name = case_dir.name
        for channel, suffix in MODALITY_SUFFIX.items():
            src = find_file(case_dir, suffix)
            dst = images_tr / ("%s_%s.nii.gz" % (case_name, channel))
            copy_or_link(src, dst, args.copy_mode)
        seg = find_file(case_dir, "seg")
        label_dst = labels_tr / ("%s.nii.gz" % case_name)
        if not label_dst.exists():
            write_consecutive_segmentation(seg, label_dst)
        training_entries.append({
            "image": "./imagesTr/%s.nii.gz" % case_name,
            "label": "./labelsTr/%s.nii.gz" % case_name,
        })

    dataset_json = {
        "channel_names": CHANNELS,
        "labels": {
            "background": 0,
            "necrotic_non_enhancing": 1,
            "edema": 2,
            "enhancing": 3,
        },
        "numTraining": len(training_entries),
        "file_ending": ".nii.gz",
        "name": args.dataset_name,
        "training": training_entries,
    }
    with open(dataset_dir / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(dataset_json, f, indent=2)
    print("Prepared %d cases in %s" % (len(training_entries), dataset_dir))


if __name__ == "__main__":
    main()
