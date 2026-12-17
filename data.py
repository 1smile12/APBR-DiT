#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
data.py

将 BraTS 体数据转换为按 split 组织的 HDF5 切片数据集。
兼容 BraTS2023（-t1c/-t1n/-t2w/-t2f，.nii.gz）
与 BraTS2024（-t1c/-t1n/-t2w/-t2f，.nii）。
"""

import argparse
import os
import sys

import h5py
import nibabel as nib
import numpy as np
from sklearn.model_selection import train_test_split
from skimage.transform import resize
from tqdm import tqdm

MODALITY_MAPPING = {
    "t1c": "t1ce",
    "t1n": "t1",
    "t2f": "flair",
    "t2w": "t2",
    "seg": "seg",
}


# -------------------------------
# 基础 IO 与预处理
# -------------------------------
def load_nifti(path):
    """加载 NIfTI 体数据并返回 squeezed float32 数组。"""
    img = nib.load(path)
    data = img.get_fdata().astype(np.float32)
    return np.squeeze(data)


def normalize_volume(volume, percentiles=(0.5, 99.5), zero_threshold=1e-6):
    """
    在体数据前景掩膜内做百分位归一化，背景保持为零。
    避免逐切片强度漂移，同时保持干净零背景。
    """
    volume = np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0)
    mask = np.abs(volume) > zero_threshold
    if not np.any(mask):
        return np.zeros_like(volume, dtype=np.float32)

    fg_values = volume[mask]
    low, high = np.percentile(fg_values, percentiles)
    fg_values = np.clip(fg_values, low, high)

    scale = high - low
    normalized = np.zeros_like(volume, dtype=np.float32)
    if scale > 1e-6:
        normalized[mask] = (fg_values - low) / scale
    else:
        normalized[mask] = 0.0
    return normalized.astype(np.float32)


def find_modality_file(case_dir, target_modality):
    """在病例目录中查找目标模态的 NIfTI 路径。"""
    reverse_map = {}
    for src_key, dst_mod in MODALITY_MAPPING.items():
        reverse_map.setdefault(dst_mod, []).append(src_key)

    possible_keys = reverse_map.get(target_modality, []) + [target_modality]
    for fname in os.listdir(case_dir):
        lower_fname = fname.lower()
        for key in possible_keys:
            if key in lower_fname and lower_fname.endswith((".nii.gz", ".nii")):
                return os.path.join(case_dir, fname)
    return None


def resize_slice(slice_2d, target_size):
    if slice_2d.shape == target_size:
        return slice_2d.astype(np.float32)
    return resize(
        slice_2d,
        target_size,
        order=3,
        preserve_range=True,
        anti_aliasing=True,
    ).astype(np.float32)


def process_case(
    case_dir,
    case_id,
    modalities=("flair", "t1", "t1ce", "t2"),
    target_size=(256, 256),
    slice_axis=2,
    zero_threshold=1e-6,
    foreground_ratio_thresh=0.01,
):
    """
    将一个 3D 病例转换为对齐的 2D 切片。

    Returns:
        samples: float32 数组，形状 (N, C, H, W)
        slice_indices: int 数组，形状 (N,)
    """
    volumes = {}
    num_slices_list = []

    for modality in modalities:
        nii_path = find_modality_file(case_dir, modality)
        if nii_path is None:
            print(f"Warning: {modality} not found for {case_id}, skipping case.")
            return None, None

        volume = load_nifti(nii_path)
        if volume.ndim != 3:
            raise ValueError(
                f"Expected 3D volume, got shape {volume.shape} for {case_id} {modality}"
            )

        volume = np.moveaxis(volume, slice_axis, 0)
        volumes[modality] = normalize_volume(volume, zero_threshold=zero_threshold)
        num_slices_list.append(volumes[modality].shape[0])

    if len(set(num_slices_list)) != 1:
        raise ValueError(
            f"Slice counts mismatch for {case_id}: "
            f"{dict(zip(modalities, num_slices_list))}"
        )

    num_slices = num_slices_list[0]
    kept_samples = []
    kept_slice_indices = []

    for slice_idx in range(num_slices):
        channel_slices = []
        foreground_union = None

        for modality in modalities:
            slice_2d = volumes[modality][slice_idx, :, :]
            slice_2d = resize_slice(slice_2d, target_size)
            channel_slices.append(slice_2d)

            current_fg = slice_2d > zero_threshold
            if foreground_union is None:
                foreground_union = current_fg
            else:
                foreground_union |= current_fg

        foreground_ratio = float(foreground_union.mean())
        if foreground_ratio < foreground_ratio_thresh:
            continue

        kept_samples.append(np.stack(channel_slices, axis=0))
        kept_slice_indices.append(slice_idx)

    if not kept_samples:
        print(f"Warning: no usable slices found for {case_id}.")
        return None, None

    samples = np.stack(kept_samples, axis=0).astype(np.float32)
    slice_indices = np.asarray(kept_slice_indices, dtype=np.int32)
    skipped = num_slices - len(kept_samples)
    print(
        f"  {case_id}: kept {len(kept_samples)} slices, skipped {skipped} "
        f"(foreground threshold={foreground_ratio_thresh:.3f})"
    )
    return samples, slice_indices


# -------------------------------
# HDF5 写入
# -------------------------------
def append_to_h5(h5_file, samples, case_id, slice_indices):
    num_new = samples.shape[0]
    if num_new == 0:
        return

    images_ds = h5_file["images"]
    slice_idx_ds = h5_file["slice_idx"]
    case_id_ds = h5_file["case_id"]

    start = images_ds.shape[0]
    end = start + num_new

    images_ds.resize((end,) + images_ds.shape[1:])
    slice_idx_ds.resize((end,))
    case_id_ds.resize((end,))

    images_ds[start:end] = samples
    slice_idx_ds[start:end] = slice_indices
    case_id_ds[start:end] = [case_id] * num_new


def init_h5(output_path, modalities, target_size, slice_axis, foreground_ratio_thresh):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    str_dtype = h5py.string_dtype(encoding="utf-8")
    h5_file = h5py.File(output_path, "w")
    h5_file.create_dataset(
        "images",
        shape=(0, len(modalities), target_size[0], target_size[1]),
        maxshape=(None, len(modalities), target_size[0], target_size[1]),
        chunks=(1, len(modalities), target_size[0], target_size[1]),
        dtype=np.float32,
        compression="gzip",
    )
    h5_file.create_dataset("slice_idx", shape=(0,), maxshape=(None,), dtype=np.int32)
    h5_file.create_dataset("case_id", shape=(0,), maxshape=(None,), dtype=str_dtype)
    h5_file.attrs["modality_order"] = np.asarray(modalities, dtype=str_dtype)
    h5_file.attrs["target_size"] = np.asarray(target_size, dtype=np.int32)
    h5_file.attrs["slice_axis"] = int(slice_axis)
    h5_file.attrs["foreground_ratio_thresh"] = float(foreground_ratio_thresh)
    return h5_file


# -------------------------------
# 病例扫描
# -------------------------------
def find_case_directories(root_dir):
    """递归查找包含 NIfTI 文件的病例目录。"""
    case_dirs = []
    possible_split_dirs = ["train", "valid", "training", "validation", "val", "test"]
    for split_name in possible_split_dirs:
        split_path = os.path.join(root_dir, split_name)
        if os.path.isdir(split_path):
            for case in os.listdir(split_path):
                case_path = os.path.join(split_path, case)
                if os.path.isdir(case_path):
                    case_dirs.append((case_path, split_name))
            return case_dirs

    # 如果没有已知的 split 子目录，将全部一级子目录视为病例
    for item in os.listdir(root_dir):
        item_path = os.path.join(root_dir, item)
        if os.path.isdir(item_path) and any(
            fname.lower().endswith((".nii.gz", ".nii"))
            for fname in os.listdir(item_path)
        ):
            case_dirs.append((item_path, None))
    return case_dirs


# -------------------------------
# 构建 split
# -------------------------------
def build_split(output_path, case_list, args):
    if not case_list:
        return 0

    target_size = tuple(args.target_size)
    total_samples = 0
    with init_h5(
        output_path=output_path,
        modalities=args.modalities,
        target_size=target_size,
        slice_axis=args.slice_axis,
        foreground_ratio_thresh=args.foreground_ratio_thresh,
    ) as h5_file:
        for case_path in tqdm(case_list, desc=os.path.basename(output_path)):
            case_id = os.path.basename(case_path).replace(" ", "_").replace(".", "_")
            samples, slice_indices = process_case(
                case_dir=case_path,
                case_id=case_id,
                modalities=args.modalities,
                target_size=target_size,
                slice_axis=args.slice_axis,
                foreground_ratio_thresh=args.foreground_ratio_thresh,
            )
            if samples is None:
                continue

            append_to_h5(h5_file, samples, case_id, slice_indices)
            total_samples += samples.shape[0]

    return total_samples


# -------------------------------
# 主入口
# -------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Convert BraTS volumes into split-level HDF5 slice datasets."
    )
    parser.add_argument("--input", required=True,
                        help="Root directory of the BraTS dataset")
    parser.add_argument("--output", required=True,
                        help="Output directory for train.h5 / valid.h5 / test.h5")
    parser.add_argument("--val_ratio", type=float, default=0.1,
                        help="Validation split ratio (default 0.1)")
    parser.add_argument("--test_ratio", type=float, default=0.1,
                        help="Test split ratio (default 0.1)")
    parser.add_argument("--train_subdir", default="train",
                        help="Training split name")
    parser.add_argument("--valid_subdir", default="valid",
                        help="Validation split name")
    parser.add_argument("--test_subdir", default="test",
                        help="Test split name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--target_size", type=int, nargs=2, default=[256, 256],
                        help="Resize slices to (H, W)")
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=["flair", "t1", "t1ce", "t2"],
        help="Modalities to extract",
    )
    parser.add_argument("--no_split", action="store_true",
                        help="Do not create any split (use all data as train)")
    parser.add_argument(
        "--slice_axis",
        type=int,
        default=2,
        choices=[0, 1, 2],
        help="Slice axis: 0=sagittal, 1=coronal, 2=axial",
    )
    parser.add_argument(
        "--foreground-ratio-thresh",
        type=float,
        default=0.01,
        help="Minimum foreground ratio required to keep a slice",
    )
    args = parser.parse_args()

    case_items = find_case_directories(args.input)
    if not case_items:
        sys.exit(f"No case directories found in {args.input}")

    # -------------------------------
    # 划分逻辑
    # -------------------------------
    if args.no_split:
        # 不划分，全部作为训练集（评估 BraTS2024 时使用）
        train_cases = [c[0] if isinstance(c, tuple) else c for c in case_items]
        valid_cases = []
        test_cases = []

    else:
        # 检查是否存在预设 split 子目录
        if case_items and isinstance(case_items[0], tuple) and case_items[0][1] is not None:
            # 按子目录名归类
            train_cases = [p for p, s in case_items
                           if s and s.lower() in ["train", "training"]]
            valid_cases = [p for p, s in case_items
                           if s and s.lower() in ["valid", "validation", "val"]]
            test_cases = [p for p, s in case_items
                          if s and s.lower() in ["test", "testing"]]

            # 如果某些 split 缺失，用全集重新划分
            if not (train_cases and valid_cases and test_cases):
                all_cases = [p for p, _ in case_items]

                if args.test_ratio == 0 and args.val_ratio == 0:
                    train_cases, valid_cases, test_cases = all_cases, [], []
                elif args.test_ratio == 0:
                    train_cases, valid_cases = train_test_split(
                        all_cases, test_size=args.val_ratio, random_state=args.seed
                    )
                    test_cases = []
                elif args.val_ratio == 0:
                    train_cases, test_cases = train_test_split(
                        all_cases, test_size=args.test_ratio, random_state=args.seed
                    )
                    valid_cases = []
                else:
                    train_ratio = 1.0 - args.val_ratio - args.test_ratio
                    train_temp, test_cases = train_test_split(
                        all_cases, test_size=args.test_ratio, random_state=args.seed
                    )
                    val_fraction = args.val_ratio / (train_ratio + args.val_ratio)
                    train_cases, valid_cases = train_test_split(
                        train_temp, test_size=val_fraction, random_state=args.seed
                    )

        else:
            # 没有 split 信息，从零开始划分
            all_cases = [c[0] if isinstance(c, tuple) else c for c in case_items]

            if args.test_ratio == 0 and args.val_ratio == 0:
                train_cases, valid_cases, test_cases = all_cases, [], []
            elif args.test_ratio == 0:
                train_cases, valid_cases = train_test_split(
                    all_cases, test_size=args.val_ratio, random_state=args.seed
                )
                test_cases = []
            elif args.val_ratio == 0:
                train_cases, test_cases = train_test_split(
                    all_cases, test_size=args.test_ratio, random_state=args.seed
                )
                valid_cases = []
            else:
                train_ratio = 1.0 - args.val_ratio - args.test_ratio
                train_temp, test_cases = train_test_split(
                    all_cases, test_size=args.test_ratio, random_state=args.seed
                )
                val_fraction = args.val_ratio / (train_ratio + args.val_ratio)
                train_cases, valid_cases = train_test_split(
                    train_temp, test_size=val_fraction, random_state=args.seed
                )

    os.makedirs(args.output, exist_ok=True)

    # 训练集
    train_path = os.path.join(args.output, f"{args.train_subdir}.h5")
    train_count = build_split(train_path, train_cases, args)
    print(f"Saved {train_count} samples to {train_path}")

    # 验证集
    if valid_cases:
        valid_path = os.path.join(args.output, f"{args.valid_subdir}.h5")
        valid_count = build_split(valid_path, valid_cases, args)
        print(f"Saved {valid_count} samples to {valid_path}")

    # 测试集
    if test_cases:
        test_path = os.path.join(args.output, f"{args.test_subdir}.h5")
        test_count = build_split(test_path, test_cases, args)
        print(f"Saved {test_count} samples to {test_path}")

    print("Done.")


if __name__ == "__main__":
    main()