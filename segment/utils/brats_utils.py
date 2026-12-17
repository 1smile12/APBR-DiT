import os
import random
import numpy as np
import nibabel as nib
from skimage.transform import resize
import torch
from torch.utils.data import Dataset


# ---------------- 文件查找 ----------------
def find_nifti(case_dir, modality):
    """
    modality: 't1' (t1n), 't1ce' (t1c), 't2' (t2w), 'flair' (t2f), 'seg'
    """
    mapping = {
        't1':    't1n',
        't1ce':  't1c',
        't2':    't2w',
        'flair': 't2f',
        'seg':   'seg',
    }
    key = mapping[modality]
    for fname in os.listdir(case_dir):
        if key in fname.lower() and fname.endswith('.nii.gz'):
            return os.path.join(case_dir, fname)
    raise FileNotFoundError(f"Modality {modality} not found in {case_dir}")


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
    norm = np.zeros_like(volume, dtype=np.float32)
    if scale > 1e-6:
        norm[mask] = (v - low) / scale
    return norm


def resize_volume(volume, target_shape, order=3):
    return resize(volume, target_shape, order=order,
                  preserve_range=True, anti_aliasing=True)


def load_case(case_dir, target_shape=(128, 128, 128)):
    """
    加载一个病例的四个模态和分割，重采样到 target_shape。
    返回:
      img: (4, D, H, W) 顺序: t1, t1ce, t2, flair
      seg: (D, H, W) uint8, 标签合并 4→3
    """
    mods = ['t1', 't1ce', 't2', 'flair']
    volumes = {}
    for mod in mods:
        path = find_nifti(case_dir, mod)
        vol = load_volume(path)
        vol = resize_volume(vol, target_shape, order=3)
        volumes[mod] = normalize_volume(vol)

    seg_path = find_nifti(case_dir, 'seg')
    seg = load_volume(seg_path).astype(np.uint8)
    seg = resize_volume(seg, target_shape, order=0).astype(np.uint8)
    seg = np.where(seg == 4, 3, seg)  # 合并 ET 标签

    img = np.stack(
        [volumes['t1'], volumes['t1ce'], volumes['t2'], volumes['flair']],
        axis=0
    )
    return img, seg


# ---------------- 数据集（支持 modality dropout） ----------------
class BraTS3DDataset(Dataset):
    """
    - transform=True 时启用数据增强 + modality dropout
    - modality_dropout_prob: 每个样本以该概率随机将某个模态通道置零，
      使模型在训练中见过"缺失模态"的输入分布，提高评估时的鲁棒性。
    """

    def __init__(self, data_root, case_list,
                 target_shape=(128, 128, 128),
                 transform=None,
                 modality_dropout_prob=0.0):
        self.data_root = data_root
        self.case_list = case_list
        self.target_shape = target_shape
        self.transform = transform
        self.modality_dropout_prob = modality_dropout_prob

    def __len__(self):
        return len(self.case_list)

    def __getitem__(self, idx):
        case_id = self.case_list[idx]
        case_dir = os.path.join(self.data_root, case_id)
        img, seg = load_case(case_dir, self.target_shape)

        if self.transform:
            # 水平翻转增强（沿最后一维）
            if np.random.random() < 0.5:
                img = np.flip(img, axis=-1).copy()
                seg = np.flip(seg, axis=-1).copy()

            # Modality dropout：随机将某个模态通道置零
            if self.modality_dropout_prob > 0 and \
               np.random.random() < self.modality_dropout_prob:
                miss_ch = np.random.randint(0, img.shape[0])  # 4 个通道之一
                img[miss_ch] = 0.0

        img = torch.from_numpy(img).float()
        seg = torch.from_numpy(seg).long()
        return img, seg


# ---------------- 病例划分 ----------------
def split_cases(data_root, val_split=0.2, test_split=0.1, seed=42):
    """
    按 case_id 划分（先排序 → seed 打乱 → 前 test → 中间 val → 剩余 train）
    """
    all_cases = sorted(
        [d for d in os.listdir(data_root)
         if os.path.isdir(os.path.join(data_root, d))]
    )
    random.seed(seed)
    random.shuffle(all_cases)

    n_total = len(all_cases)
    n_test = int(round(n_total * test_split))
    n_val = int(round(n_total * val_split))

    test_cases = all_cases[:n_test]
    val_cases = all_cases[n_test:n_test + n_val]
    train_cases = all_cases[n_test + n_val:]
    return train_cases, val_cases, test_cases