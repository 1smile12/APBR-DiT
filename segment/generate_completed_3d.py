#!/usr/bin/env python3
"""
生成 completed 目录：从原始 NIfTI 切分 → 合成缺失模态 → 重建为 NIfTI。

修复要点：
  1. sys.path 插入 /opt/data/private/exp/DiT-main（completion_modules 的父目录）
  2. 所有导入失败、初始化失败都会打印完整 traceback
  3. 支持 --max-cases 快速验证

用法：
    python generate_completed_3d.py \
        --input /opt/data/private/DATA/BraTS/BraTS2023/train \
        --oracle-dir /opt/data/private/exp/DiT-main/eval/T1CE_missing/oracle \
        --output /opt/data/private/exp/DiT-main/eval/T1CE_missing/completed \
        --missing-modality t1ce \
        --diffusion-ckpt /opt/data/private/exp/DiT-main/results_mri/009-DiT-S-8-t1ce-best/best.pt \
        --max-cases 3
"""
import os
import sys
import argparse
import traceback
import shutil
import numpy as np
import nibabel as nib
from skimage.transform import resize

print("=" * 70)
print("[Boot] generate_completed_3d.py starting")
print(f"[Boot] Python: {sys.version.split()[0]}")
print(f"[Boot] CWD:    {os.getcwd()}")
print("=" * 70)

# ---------- 关键修正：正确的 sys.path ----------
DIT_ROOT = '/opt/data/private/exp/DiT-main'          # completion_modules 的父目录
SEG_ROOT = '/opt/data/private/exp/DiT-main/segment'  # segnet_model.py 所在目录
for p in [DIT_ROOT, SEG_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)
        print(f"[Boot] sys.path inserted: {p}")

# ---------- 诊断导入 ----------
try:
    from completion_modules.availability_prompt_diffusion import AvailabilityAwareDiffusionSampler
    print("[Boot] OK: AvailabilityAwareDiffusionSampler imported")
except Exception:
    print("[Boot] FATAL: cannot import AvailabilityAwareDiffusionSampler")
    traceback.print_exc()
    sys.exit(1)

try:
    import torch
    from tqdm import tqdm
    print(f"[Boot] torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")
except Exception:
    print("[Boot] FATAL: cannot import torch/tqdm")
    traceback.print_exc()
    sys.exit(1)


# ---------- 命名映射 ----------
MODALITY_KEYS = {
    't1':    ['t1n', '_t1_', '_t1.', '-t1.'],
    't1ce':  ['t1c', 't1ce'],
    't2':    ['t2w', '_t2_', '_t2.', '-t2.'],
    'flair': ['t2f', 'flair'],
    'seg':   ['seg'],
}


def find_file(case_dir, mod):
    for f in os.listdir(case_dir):
        low = f.lower()
        if not (low.endswith('.nii.gz') or low.endswith('.nii')):
            continue
        for key in MODALITY_KEYS[mod]:
            if key in low:
                return os.path.join(case_dir, f)
    return None


def load_nifti(path):
    img = nib.load(path)
    return img, np.squeeze(img.get_fdata().astype(np.float32))


def save_nifti(data, ref_img, path):
    new_img = nib.Nifti1Image(data.astype(np.float32), ref_img.affine, ref_img.header)
    nib.save(new_img, path)


def normalize_2d(sl, percentiles=(0.5, 99.5)):
    """与 2D 预处理一致的逐切片百分位归一化"""
    mask = np.abs(sl) > 1e-6
    if not np.any(mask):
        return np.zeros_like(sl, dtype=np.float32), 0.0, 1.0, mask
    v = sl[mask]
    low, high = np.percentile(v, percentiles)
    v_clip = np.clip(v, low, high)
    norm = np.zeros_like(sl, dtype=np.float32)
    if high - low > 1e-6:
        norm[mask] = (v_clip - low) / (high - low)
    return norm, low, high, mask


def denormalize_2d(norm, low, high, mask):
    out = np.zeros_like(norm, dtype=np.float32)
    out[mask] = norm[mask] * (high - low) + low
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--oracle-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--missing-modality', required=True,
                        choices=['t1', 't1ce', 't2', 'flair'])
    parser.add_argument('--diffusion-ckpt', required=True)
    parser.add_argument('--target-shape-2d', type=int, nargs=2, default=[256, 256])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-cases', type=int, default=0,
                        help='只处理前 N 个病例（0=全部）')
    args = parser.parse_args()

    print(f"\n[Args] input          = {args.input}")
    print(f"[Args] oracle-dir     = {args.oracle_dir}")
    print(f"[Args] output         = {args.output}")
    print(f"[Args] missing-mod    = {args.missing_modality}")
    print(f"[Args] diffusion-ckpt = {args.diffusion_ckpt}")
    print(f"[Args] device         = {args.device}")

    # ---- 路径检查 ----
    for path, name in [(args.input, '--input'),
                       (args.oracle_dir, '--oracle-dir')]:
        if not os.path.isdir(path):
            print(f"[FATAL] {name} is not a directory: {path}")
            sys.exit(1)
    if not os.path.isfile(args.diffusion_ckpt):
        print(f"[FATAL] --diffusion-ckpt not found: {args.diffusion_ckpt}")
        sys.exit(1)

    os.makedirs(args.output, exist_ok=True)
    device = torch.device(args.device)

    # ---- 初始化采样器 ----
    print("\n[Sampler] Initializing AvailabilityAwareDiffusionSampler ...")
    try:
        sampler = AvailabilityAwareDiffusionSampler(
            args.diffusion_ckpt,
            device,
            use_structure_prior=False,
        )
        sampler.target_mod = args.missing_modality
        print(f"[Sampler] OK. target_mod = {sampler.target_mod}")
    except Exception:
        print("[Sampler] FATAL during initialization:")
        traceback.print_exc()
        sys.exit(1)

    # ---- 收集病例 ----
    case_dirs = sorted([d for d in os.listdir(args.input)
                        if os.path.isdir(os.path.join(args.input, d))])
    if args.max_cases > 0:
        case_dirs = case_dirs[:args.max_cases]
    print(f"\n[Data] {len(case_dirs)} cases to process")
    if not case_dirs:
        print("[FATAL] No cases found in --input")
        sys.exit(1)

    all_mods = ['t1', 't1ce', 't2', 'flair']
    source_mods = [m for m in all_mods if m != args.missing_modality]
    target_2d = tuple(args.target_shape_2d)

    # ---- 逐病例 ----
    for ci, case_id in enumerate(case_dirs, 1):
        print(f"\n[Case {ci}/{len(case_dirs)}] {case_id}")
        src_dir = os.path.join(args.input, case_id)
        oracle_case = os.path.join(args.oracle_dir, case_id)
        out_case = os.path.join(args.output, case_id)
        os.makedirs(out_case, exist_ok=True)

        try:
            missing_path = find_file(src_dir, args.missing_modality)
            if missing_path is None:
                print(f"  [Skip] missing modality file not found")
                continue
            missing_img, missing_vol = load_nifti(missing_path)
            H, W, D = missing_vol.shape
            print(f"  volume shape = {missing_vol.shape}")

            # 预加载源模态
            src_vols = {}
            for mod in source_mods:
                p = find_file(src_dir, mod)
                if p is None:
                    raise FileNotFoundError(f"source mod {mod} missing")
                _, vol = load_nifti(p)
                src_vols[mod] = vol

            synth_vol = np.zeros_like(missing_vol, dtype=np.float32)
            z_iter = tqdm(range(D), desc=f"  synth", leave=False)
            for z in z_iter:
                avail = {}
                for mod in source_mods:
                    sl = src_vols[mod][:, :, z]
                    norm_sl, _, _, _ = normalize_2d(sl)
                    norm_sl = resize(norm_sl, target_2d, order=3,
                                     preserve_range=True,
                                     anti_aliasing=True).astype(np.float32)
                    avail[mod] = norm_sl

                synth_2d = sampler.sample_target_modality(
                    avail, quality_scores=None,
                    seed=args.seed + z, progress=False
                )
                synth_2d = np.clip(synth_2d, 0, 1)

                # 逆 resize 回原始尺寸
                synth_full = resize(synth_2d, (H, W), order=3,
                                    preserve_range=True,
                                    anti_aliasing=True).astype(np.float32)

                # 逆归一化
                _, low, high, mask = normalize_2d(missing_vol[:, :, z])
                synth_vol[:, :, z] = denormalize_2d(synth_full, low, high, mask)

            save_nifti(synth_vol, missing_img,
                       os.path.join(out_case, f'{args.missing_modality}.nii.gz'))

            # 复制其余模态（从 oracle 复制，保证和 seg 一致）
            for mod in ['t1', 't1ce', 't2', 'flair', 'seg']:
                if mod == args.missing_modality:
                    continue
                src = os.path.join(oracle_case, f'{mod}.nii.gz')
                dst = os.path.join(out_case, f'{mod}.nii.gz')
                if os.path.exists(src):
                    shutil.copy(src, dst)

            print(f"  [OK] saved to {out_case}")

        except Exception:
            print(f"  [Error] case {case_id} failed:")
            traceback.print_exc()
            continue

    print(f"\n[Done] Completed dir: {args.output}")


if __name__ == '__main__':
    try:
        main()
    except Exception:
        print("[FATAL] Uncaught exception in main()")
        traceback.print_exc()
        sys.exit(1)