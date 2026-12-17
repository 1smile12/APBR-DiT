#!/usr/bin/env python3
"""
将多个 BraTS 目录转换为按病例文件夹存储的 2D 切片 .npy 文件。
支持同时处理 BraTS2021、BraTS2023 等不同年份数据。

使用示例：
python prepare_segmentation_data_npy.py \
    --input D:/smile/project/BraTS/BraTS2023/train D:/smile/project/BraTS/BraTS2021/train \
    --output ./seg_slices \
    --prefixes 2023_ 2021_ \
    --only_mid   # 只保存每个病例的中间切片
"""
import os
import argparse
import numpy as np
import nibabel as nib
from skimage.transform import resize

MODALITY_FILES = {
    "t1": ("t1n", "t1"),
    "t1ce": ("t1c", "t1ce"),
    "t2": ("t2w", "t2"),
    "flair": ("t2f", "flair"),
    "seg": ("seg", "seg"),
}


def find_nifti(case_dir, modality):
    candidates = MODALITY_FILES[modality]
    for fname in os.listdir(case_dir):
        lower = fname.lower()
        for cand in candidates:
            if cand in lower and lower.endswith((".nii.gz", ".nii")):
                return os.path.join(case_dir, fname)
    return None


def load_volume(path):
    return np.squeeze(nib.load(path).get_fdata().astype(np.float32))


def normalize_volume(volume, percentiles=(0.5, 99.5)):
    mask = np.abs(volume) > 1e-6
    if not np.any(mask):
        return np.zeros_like(volume, dtype=np.float32)
    v = volume[mask]
    low, high = np.percentile(v, percentiles)
    v = np.clip(v, low, high)
    scale = high - low
    normalized = np.zeros_like(volume, dtype=np.float32)
    if scale > 1e-6:
        normalized[mask] = (v - low) / scale
    return normalized


def process_case(case_dir, case_id, output_root, target_size=(256, 256),
                 slice_axis=2, foreground_thresh=0.01, only_mid=False):
    mods = ["t1", "t1ce", "t2", "flair"]
    volumes = {}
    for mod in mods:
        path = find_nifti(case_dir, mod)
        if path is None:
            raise FileNotFoundError(f"{case_id} 缺少 {mod}")
        vol = load_volume(path)
        vol = np.moveaxis(vol, slice_axis, 0)
        volumes[mod] = normalize_volume(vol)

    seg_path = find_nifti(case_dir, "seg")
    if seg_path is None:
        raise FileNotFoundError(f"{case_id} 缺少 seg")
    seg_vol = load_volume(seg_path).astype(np.uint8)
    seg_vol = np.moveaxis(seg_vol, slice_axis, 0)

    if not all(v.shape[0] == seg_vol.shape[0] for v in volumes.values()):
        raise ValueError(f"{case_id} 切片数不一致")

    num_slices = seg_vol.shape[0]
    case_out = os.path.join(output_root, case_id)
    os.makedirs(case_out, exist_ok=True)

    # 确定要处理的切片索引列表
    if only_mid:
        # 只取中间切片
        mid_idx = num_slices // 2
        slice_indices = [mid_idx]
    else:
        slice_indices = range(num_slices)

    saved = 0
    for i in slice_indices:
        slices = []
        fg_union = None
        for mod in mods:
            sl = volumes[mod][i]
            sl = resize(sl, target_size, order=3, preserve_range=True,
                        anti_aliasing=True).astype(np.float32)
            slices.append(sl)
            fg = sl > 1e-6
            fg_union = fg if fg_union is None else fg_union | fg

        # 如果只保存中间切片且前景不足，可以选择跳过或强制保存
        # 这里保留原逻辑：前景比例低于阈值则跳过
        if np.mean(fg_union) < foreground_thresh:
            if only_mid:
                print(f"  {case_id}: 中间切片前景不足 ({np.mean(fg_union):.4f} < {foreground_thresh})，跳过该病例")
            continue

        for mod, arr in zip(mods, slices):
            np.save(os.path.join(case_out, f"{mod}_slice{i:03d}.npy"), arr)

        lbl = seg_vol[i]
        lbl = np.where(lbl == 4, 3, lbl).astype(np.uint8)
        lbl = resize(lbl.astype(float), target_size, order=0,
                     preserve_range=True, anti_aliasing=False).astype(np.uint8)
        np.save(os.path.join(case_out, f"seg_slice{i:03d}.npy"), lbl)
        saved += 1
        if only_mid:
            # 如果只保存中间切片，处理完即退出循环
            break

    return saved


def collect_case_dirs(input_dir):
    """递归获取所有包含 NIfTI 文件的子目录"""
    case_dirs = []
    for root, dirs, files in os.walk(input_dir):
        if any(f.endswith(".nii.gz") for f in files):
            case_dirs.append(root)
    return case_dirs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True,
                        help="一个或多个 BraTS 根目录（例如 train 文件夹）")
    parser.add_argument("--output", required=True, help="输出文件夹")
    parser.add_argument("--prefixes", nargs="*", default=None,
                        help="与输入目录一一对应的病例 ID 前缀（如 2021_ 2023_），可选")
    parser.add_argument("--target-size", type=int, nargs=2, default=[256, 256])
    parser.add_argument("--slice-axis", type=int, default=2,
                        help="0=sagittal, 1=coronal, 2=axial")
    parser.add_argument("--foreground-thresh", type=float, default=0.01,
                        help="前景比例阈值，低于此值则丢弃切片")
    parser.add_argument("--only-mid", action="store_true",
                        help="仅保存每个病例的中间切片（若前景不足则跳过该病例）")
    args = parser.parse_args()

    inputs = args.input
    prefixes = args.prefixes if args.prefixes else [""] * len(inputs)

    if len(prefixes) != len(inputs):
        raise ValueError("--prefixes 的数量应与 --input 目录数量一致")

    os.makedirs(args.output, exist_ok=True)
    total_slices = 0

    for input_dir, prefix in zip(inputs, prefixes):
        print(f"\n处理目录: {input_dir}")
        case_dirs = collect_case_dirs(input_dir)
        if not case_dirs:
            print(f"  未找到 NIfTI 文件，跳过")
            continue
        print(f"  找到 {len(case_dirs)} 个病例")

        for case_dir in case_dirs:
            original_case_id = os.path.basename(case_dir)
            case_id = prefix + original_case_id
            try:
                n = process_case(case_dir, case_id, args.output,
                                 tuple(args.target_size), args.slice_axis,
                                 args.foreground_thresh, args.only_mid)
                total_slices += n
                if args.only_mid:
                    print(f"    {case_id}: 保存中间切片 {1 if n>0 else 0}")
                else:
                    print(f"    {case_id}: 保存 {n} 个切片")
            except Exception as e:
                print(f"    跳过 {case_id}: {e}")

    print(f"\n完成！共生成 {total_slices} 个切片，保存在 {args.output}")


if __name__ == "__main__":
    main()