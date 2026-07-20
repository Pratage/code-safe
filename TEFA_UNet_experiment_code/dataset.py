import os
import random

import numpy as np
import torch


def case_id(path):
    return os.path.splitext(os.path.basename(path))[0].rsplit("_", 1)[0]


def slice_id(path):
    return int(os.path.splitext(os.path.basename(path))[0].rsplit("_", 1)[1])


class Dataset(torch.utils.data.Dataset):
    def __init__(self, args, img_paths, mask_paths, aug=False):
        self.args = args
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.aug = aug
        self.context_slices = int(getattr(args, "context_slices", 1))
        if self.context_slices < 1 or self.context_slices % 2 != 1:
            raise ValueError("context_slices must be a positive odd integer")
        self.image_by_case_slice = {
            (case_id(path), slice_id(path)): path
            for path in self.img_paths
        }

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        mask_path = self.mask_paths[idx]

        if self.context_slices == 1:
            image = np.load(img_path)
        else:
            cid = case_id(img_path)
            sid = slice_id(img_path)
            radius = self.context_slices // 2
            context_images = []
            for offset in range(-radius, radius + 1):
                context_path = self.image_by_case_slice.get((cid, sid + offset), img_path)
                context_images.append(np.load(context_path))
            image = np.concatenate(context_images, axis=2)

        mask = np.load(mask_path)
        label = np.stack([
            np.isin(mask, (1, 2, 4)).astype(np.float32),
            np.isin(mask, (1, 4)).astype(np.float32),
            (mask == 4).astype(np.float32),
        ], axis=-1)

        if self.aug:
            if random.random() > 0.5:
                image = image[:, ::-1, :]
                label = label[:, ::-1, :]
            if random.random() > 0.5:
                image = image[::-1, :, :]
                label = label[::-1, :, :]
            if random.random() > 0.5:
                k = random.randint(1, 3)
                image = np.rot90(image, k, axes=(0, 1))
                label = np.rot90(label, k, axes=(0, 1))

        image = image.transpose((2, 0, 1)).copy().astype("float32")
        label = label.transpose((2, 0, 1)).copy().astype("float32")
        return image, label
