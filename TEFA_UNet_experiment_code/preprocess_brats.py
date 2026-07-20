import argparse
from pathlib import Path

import cv2
import numpy as np
import SimpleITK as sitk


MODALITIES = ("flair", "t1", "t1ce", "t2")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", required=True, help="Folder containing BraTS case folders")
    parser.add_argument("--output-root", required=True, help="Output folder containing trainImage and trainMask")
    parser.add_argument("--size", default=160, type=int, help="Output slice size")
    parser.add_argument("--keep-empty", action="store_true", help="Keep slices without tumor labels")
    return parser.parse_args()


def find_case_files(case_dir):
    files = {}
    for modality in MODALITIES:
        matches = sorted(case_dir.glob("*_%s.nii.gz" % modality))
        if not matches:
            matches = sorted(case_dir.glob("*-%s.nii.gz" % modality))
        if not matches:
            raise FileNotFoundError("Missing %s image in %s" % (modality, case_dir))
        files[modality] = matches[0]

    seg_matches = sorted(case_dir.glob("*_seg.nii.gz"))
    if not seg_matches:
        seg_matches = sorted(case_dir.glob("*-seg.nii.gz"))
    if not seg_matches:
        raise FileNotFoundError("Missing segmentation in %s" % case_dir)
    files["seg"] = seg_matches[0]
    return files


def read_volume(path):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def normalize_modality(volume):
    volume = volume.astype(np.float32)
    mask = volume > 0
    if not np.any(mask):
        return np.zeros_like(volume, dtype=np.float32)
    values = volume[mask]
    std = values.std()
    if std < 1e-6:
        std = 1.0
    normalized = (volume - values.mean()) / std
    normalized = np.clip(normalized, -5.0, 5.0)
    normalized[~mask] = -9.0
    return normalized.astype(np.float32)


def process_case(case_dir, image_dir, mask_dir, size, keep_empty):
    files = find_case_files(case_dir)
    volumes = [normalize_modality(read_volume(files[m])) for m in MODALITIES]
    seg = read_volume(files["seg"]).astype(np.uint8)
    written = 0
    for z in range(seg.shape[0]):
        mask_slice = seg[z]
        if not keep_empty and not np.any(mask_slice):
            continue
        image_slice = np.stack([
            cv2.resize(v[z], (size, size), interpolation=cv2.INTER_LINEAR)
            for v in volumes
        ], axis=-1).astype(np.float32)
        label_slice = cv2.resize(mask_slice, (size, size), interpolation=cv2.INTER_NEAREST)
        stem = "%s_%03d.npy" % (case_dir.name, z)
        np.save(image_dir / stem, image_slice)
        np.save(mask_dir / stem, label_slice.astype(np.uint8))
        written += 1
    return written


def main():
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    image_dir = output_root / "trainImage"
    mask_dir = output_root / "trainMask"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    case_dirs = sorted([p for p in input_root.iterdir() if p.is_dir()])
    if not case_dirs:
        raise RuntimeError("No case folders found in %s" % input_root)
    total_slices = 0
    for index, case_dir in enumerate(case_dirs, 1):
        written = process_case(case_dir, image_dir, mask_dir, args.size, args.keep_empty)
        total_slices += written
        print("[%d/%d] %s slices=%d total=%d" % (
            index, len(case_dirs), case_dir.name, written, total_slices
        ))


if __name__ == "__main__":
    main()
