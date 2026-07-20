# -*- coding: utf-8 -*-

import time
import os
import math
import argparse
import csv
from glob import glob
from collections import OrderedDict, defaultdict
import random
import warnings
from datetime import datetime

import numpy as np
from tqdm import tqdm
from scipy import ndimage

from sklearn.model_selection import train_test_split
from skimage.io import imread, imsave

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
import torchvision
from torchvision import datasets, models, transforms

from dataset import Dataset

import tefaunet
from metrics import dice_coef, batch_iou, mean_iou, iou_score, ppv, sensitivity
import losses
from utils import str2bool, count_params
import joblib
try:
    from medpy.metric.binary import hd95
except ImportError:
    hd95 = None
import imageio

# 数据路径
DEFAULT_DATA_ROOT = r"..\..\data\processed\2D"
IMG_PATH = glob(os.path.join(DEFAULT_DATA_ROOT, "testImage", "*"))
MASK_PATH = glob(os.path.join(DEFAULT_DATA_ROOT, "testMask", "*"))
TRAIN_IMG_PATH = glob(os.path.join(DEFAULT_DATA_ROOT, "trainImage", "*"))
TRAIN_MASK_PATH = glob(os.path.join(DEFAULT_DATA_ROOT, "trainMask", "*"))

# 先执行GetPicture 再执行 Calculate
MODE = 'Calculate'

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='jiu0Monkey_NestedUnet_woDS', help='model name')
    parser.add_argument('--mode', default=MODE, help='GetPicture, Calculate, or CaseCalculate')
    parser.add_argument(
        '--postprocess',
        default='none',
        choices=['none', 'nested_union'],
        help='case-level post-processing rule for CaseCalculate')
    parser.add_argument('--data-root', default=None,
                        help='override the data_root saved in args.pkl')
    args = parser.parse_args()
    return args


def ensure_model_width_args(args):
    if not hasattr(args, "base_channels"):
        args.base_channels = 32
    if not hasattr(args, "bottleneck_channels"):
        args.bottleneck_channels = 0
    if args.arch == "TransUNet" and not hasattr(args, "transunet_base_channels"):
        args.transunet_base_channels = 32
    if not hasattr(args, "transunet_embed_dim"):
        args.transunet_embed_dim = 0
    if not hasattr(args, "transunet_heads"):
        args.transunet_heads = 8
    if not hasattr(args, "transunet_layers"):
        args.transunet_layers = 4
    if not hasattr(args, "transunet_dropout"):
        args.transunet_dropout = 0.1


def case_id(path):
    return os.path.splitext(os.path.basename(path))[0].rsplit('_', 1)[0]


def slice_id(path):
    return int(os.path.splitext(os.path.basename(path))[0].rsplit('_', 1)[1])


def split_case_dataset(img_paths, mask_paths, args):
    pairs = sorted(zip(img_paths, mask_paths), key=lambda item: os.path.basename(item[0]))
    cases = sorted({case_id(img) for img, _ in pairs})
    train_cases, _ = train_test_split(
        cases, test_size=args.val_ratio, random_state=args.seed
    )
    train_cases = set(train_cases)
    val_pairs = [(img, mask) for img, mask in pairs if case_id(img) not in train_cases]
    val_img_paths, val_mask_paths = zip(*val_pairs)
    return list(val_img_paths), list(val_mask_paths), sorted(set(cases) - train_cases)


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
    ci = 1.96 * sd / np.sqrt(values.size) if values.size > 1 else 0.0
    return mean, sd, mean - ci, mean + ci, int(values.size)


def apply_region_postprocess(mask, mode):
    if mode == "none":
        return mask
    processed = mask.copy()
    if mode == "nested_union":
        processed[:, 1] = np.logical_or(processed[:, 1], processed[:, 2])
        processed[:, 0] = np.logical_or(processed[:, 0], processed[:, 1])
        return processed.astype(np.uint8)
    raise ValueError("Unsupported postprocess mode: %s" % mode)


def run_case_calculate(args, model, postprocess="none"):
    data_root = getattr(args, "data_root", DEFAULT_DATA_ROOT)
    train_img_paths = glob(os.path.join(data_root, "trainImage", "*"))
    train_mask_paths = glob(os.path.join(data_root, "trainMask", "*"))
    if not train_img_paths or not train_mask_paths:
        raise RuntimeError("No evaluation data found under %s" % data_root)
    val_img_paths, val_mask_paths, val_cases = split_case_dataset(
        train_img_paths, train_mask_paths, args
    )
    print("Starting CaseCalculate Mode...")
    print("split_level:%s" % args.split_level)
    print("seed:%s" % str(args.seed))
    print("val_ratio:%s" % str(args.val_ratio))
    print("postprocess:%s" % postprocess)
    print("val_cases:%s" % str(len(val_cases)))
    print("val_num:%s" % str(len(val_img_paths)))

    val_dataset = Dataset(args, val_img_paths, val_mask_paths)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        drop_last=False)

    predictions = defaultdict(dict)
    targets = defaultdict(dict)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with torch.no_grad():
            for i, (input, target) in tqdm(enumerate(val_loader), total=len(val_loader)):
                input = input.cuda()
                if args.deepsupervision:
                    output = model(input)[-1]
                else:
                    output = model(input)
                output = (torch.sigmoid(output).data.cpu().numpy() > 0.5).astype(np.uint8)
                output = apply_region_postprocess(output, postprocess)
                target = (target.data.cpu().numpy() > 0.5).astype(np.uint8)
                current_paths = val_img_paths[args.batch_size * i: args.batch_size * (i + 1)]
                for b, img_path in enumerate(current_paths):
                    predictions[case_id(img_path)][slice_id(img_path)] = output[b]
                    targets[case_id(img_path)][slice_id(img_path)] = target[b]

    region_names = ["WT", "TC", "ET"]
    dice_values = {name: [] for name in region_names}
    hd95_values = {name: [] for name in region_names}
    case_rows = []
    for cid in val_cases:
        pred_stack = np.stack([predictions[cid][sid] for sid in sorted(predictions[cid])], axis=1)
        target_stack = np.stack([targets[cid][sid] for sid in sorted(targets[cid])], axis=1)
        row = {"case": cid}
        for idx, name in enumerate(region_names):
            pred_region = pred_stack[idx]
            target_region = target_stack[idx]
            row["%s_Dice" % name] = binary_dice(pred_region, target_region)
            row["%s_HD95" % name] = hd95_numpy(pred_region, target_region)
            dice_values[name].append(row["%s_Dice" % name])
            hd95_values[name].append(row["%s_HD95" % name])
        case_rows.append(row)

    print("\nCase-level validation metrics")
    print("case,WT_Dice,TC_Dice,ET_Dice,WT_HD95,TC_HD95,ET_HD95")
    for row in case_rows:
        print("%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f" % (
            row["case"],
            row["WT_Dice"], row["TC_Dice"], row["ET_Dice"],
            row["WT_HD95"], row["TC_HD95"], row["ET_HD95"]))

    print("\nSummary mean +/- SD (95%% CI)")
    summary_rows = []
    for metric_name, values_by_region in [("Dice", dice_values), ("HD95", hd95_values)]:
        for name in region_names:
            mean, sd, ci_low, ci_high, count = summarize(values_by_region[name])
            print("%s %s: %.6f +/- %.6f (95%% CI %.6f-%.6f), n=%d" % (
                name, metric_name, mean, sd, ci_low, ci_high, count))
            summary_rows.append({
                "region": name,
                "metric": metric_name,
                "mean": mean,
                "sd": sd,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "n": count,
            })

    result_dir = os.path.join("models", args.name)
    os.makedirs(result_dir, exist_ok=True)
    suffix = "" if postprocess == "none" else "_%s" % postprocess
    case_csv = os.path.join(result_dir, "case_metrics%s.csv" % suffix)
    summary_csv = os.path.join(result_dir, "case_summary%s.csv" % suffix)
    case_fields = ["case", "WT_Dice", "TC_Dice", "ET_Dice", "WT_HD95", "TC_HD95", "ET_HD95"]
    with open(case_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=case_fields)
        writer.writeheader()
        writer.writerows(case_rows)
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["region", "metric", "mean", "sd", "ci_low", "ci_high", "n"])
        writer.writeheader()
        writer.writerows(summary_rows)
    print("Saved case metrics to %s" % case_csv)
    print("Saved summary metrics to %s" % summary_csv)

def main():
    val_args = parse_args()
    args = joblib.load('models/%s/args.pkl' % val_args.name)
    if val_args.data_root is not None:
        args.data_root = val_args.data_root
    ensure_model_width_args(args)

    if not os.path.exists('output3/%s' % args.name):
        os.makedirs('output3/%s' % args.name)

    print('Config -----')
    for arg in vars(args):
        print('%s: %s' % (arg, getattr(args, arg)))
    print('------------')

    joblib.dump(args, 'models/%s/args.pkl' % args.name)

    # 创建模型
    print("=> creating model %s" % args.arch)
    model = tefaunet.__dict__[args.arch](args)
    model = model.cuda()

    model.load_state_dict(torch.load('models/%s/model.pth' % args.name))
    model.eval()

    if val_args.mode == "CaseCalculate":
        run_case_calculate(args, model, val_args.postprocess)
        return

    val_dataset = Dataset(args, IMG_PATH, MASK_PATH)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        drop_last=False)

    # ========================== 模式 1: GetPicture (逻辑未受 HD 影响) ==========================
    if val_args.mode == "GetPicture":
        print("Starting GetPicture Mode...")
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with torch.no_grad():
                for i, (input, target) in tqdm(enumerate(val_loader), total=len(val_loader)):
                    input = input.cuda()
                    if args.deepsupervision:
                        output = model(input)[-1]
                    else:
                        output = model(input)

                    output = torch.sigmoid(output).data.cpu().numpy()
                    current_img_paths = IMG_PATH[args.batch_size * i : args.batch_size * (i + 1)]

                    for b in range(output.shape[0]):
                        npName = os.path.basename(current_img_paths[b])
                        rgbName = npName.replace(".npy", ".png")
                        rgbPic = np.zeros([160, 160, 3], dtype=np.uint8)
                        for idx in range(output.shape[2]):
                            for idy in range(output.shape[3]):
                                # NCR (Label 1) -> 绿色 [0, 128, 0]
                                if output[b, 0, idx, idy] > 0.5:
                                    rgbPic[idx, idy, 1] = 128
                                # ED (Label 2) -> 红色 [255, 0, 0]
                                if output[b, 1, idx, idy] > 0.5:
                                    rgbPic[idx, idy, 0] = 255
                                # ET (Label 4) -> 黄色 [255, 255, 0]
                                if output[b, 2, idx, idy] > 0.5:
                                    rgbPic[idx, idy, 0] = 255
                                    rgbPic[idx, idy, 1] = 255
                        imsave('output3/%s/%s' % (args.name, rgbName), rgbPic)

        # 保存 GT 图片
        print("Saving GT to picture...")
        val_gt_path = 'output3/%s/GT/' % args.name
        if not os.path.exists(val_gt_path): os.makedirs(val_gt_path)
        for mask_p in tqdm(MASK_PATH):
            name = os.path.basename(mask_p).replace(".npy", ".png")
            npmask = np.load(mask_p)
            GtColor = np.zeros([npmask.shape[0], npmask.shape[1], 3], dtype=np.uint8)
            for idx in range(npmask.shape[0]):
                for idy in range(npmask.shape[1]):
                    if npmask[idx, idy] == 1: GtColor[idx, idy, 0] = 255 # Red
                    elif npmask[idx, idy] == 2: GtColor[idx, idy, 1] = 128 # Green
                    elif npmask[idx, idy] == 4: # Yellow
                        GtColor[idx, idy, 0] = 255
                        GtColor[idx, idy, 1] = 255
            imageio.imwrite(val_gt_path + name, GtColor)
        print("GetPicture Done!")

    # ========================== 模式 2: Calculate (集成 HD95 并修复逻辑) ==========================
    if val_args.mode == "Calculate":
        if hd95 is None:
            raise ImportError("Calculate mode requires medpy. Use CaseCalculate for scipy-based case-level evaluation.")
        print("Starting Calculate Mode...")
        wt_dices, tc_dices, et_dices = [], [], []
        wt_sensitivities, tc_sensitivities, et_sensitivities = [], [], []
        wt_ppvs, tc_ppvs, et_ppvs = [], [], []
        wt_HD95, tc_HD95, et_HD95 = [], [], []

        # 修复点 2: 必须排序以对齐预测图与真值图
        maskPath = sorted(glob("output3/%s/GT/*.png" % args.name))
        pbPath = sorted(glob("output3/%s/*.png" % args.name))

        if len(maskPath) == 0:
            print("请先生成图片!")
            return

        for myi in tqdm(range(len(maskPath))):
            mask = imread(maskPath[myi])
            pb = imread(pbPath[myi])

            # 修复点 3: 使用矩阵运算加速并修正 ET 逻辑错误
            # WT: 任何通道有值
            wtmaskregion = np.any(mask > 0, axis=-1).astype(np.float32)
            wtpbregion   = np.any(pb > 0, axis=-1).astype(np.float32)

            # TC: 红色通道为 255 (NCR和ET)
            tcmaskregion = (mask[:, :, 0] == 255).astype(np.float32)
            tcpbregion   = (pb[:, :, 0] == 255).astype(np.float32)

            # ET: 修正判定逻辑。黄色是 [255, 255, 0]，所以判定 R=255 且 G=255
            etmaskregion = ((mask[:, :, 0] == 255) & (mask[:, :, 1] == 255)).astype(np.float32)
            etpbregion   = ((pb[:, :, 0] == 255) & (pb[:, :, 1] == 255)).astype(np.float32)

            # 通用计算函数
            def get_metrics(pred, gt, d_list, p_list, s_list, h_list):
                d_list.append(dice_coef(pred, gt))
                p_list.append(ppv(pred, gt))
                s_list.append(sensitivity(pred, gt))
                # 修改点 3: HD95 计算及非空判断
                if np.sum(pred) > 0 and np.sum(gt) > 0:
                    h_list.append(hd95(pred, gt))
                else:
                    h_list.append(0.0)

            get_metrics(wtpbregion, wtmaskregion, wt_dices, wt_ppvs, wt_sensitivities, wt_HD95)
            get_metrics(tcpbregion, tcmaskregion, tc_dices, tc_ppvs, tc_sensitivities, tc_HD95)
            get_metrics(etpbregion, etmaskregion, et_dices, et_ppvs, et_sensitivities, et_HD95)

        # 打印输出
        print('\n' + "="*30)
        print('WT Dice: %.4f | TC Dice: %.4f | ET Dice: %.4f' % (np.mean(wt_dices), np.mean(tc_dices), np.mean(et_dices)))
        print('WT HD95: %.4f | TC HD95: %.4f | ET HD95: %.4f' % (np.mean(wt_HD95), np.mean(tc_HD95), np.mean(et_HD95)))
        print("="*30)

if __name__ == '__main__':
    main()
