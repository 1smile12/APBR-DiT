import os
import random
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

class MRIComplementDataset(Dataset):
    """
    Dataset for MRI modality completion.

    Preferred layout:
        root/
            train.h5
            valid.h5
            test.h5
    Legacy layout is still supported as a fallback:
        root/
            train/
                t1/
                t2/
                t1ce/
                flair/
    """

    def __init__(
        self,
        root,
        source_mods,
        target_mod,
        image_size=256,
        split="train",
        augment=False,
        modality_dropout_prob=0.0,
        missing_modality=None,
        use_structure_prior=False,
        prior_mask=None,
        prior_dropout_prob=0.0,
        return_metadata=False,
        return_foreground_mask=False,
        return_availability=False,
    ):
        self.root = root
        self.split = split
        self.source_mods = source_mods
        self.target_mod = target_mod
        self.image_size = image_size
        self.augment = augment and (split == "train")
        self.modality_dropout_prob = modality_dropout_prob if split == "train" else 0.0
        self.missing_modality = missing_modality
        self.use_structure_prior = use_structure_prior
        self.prior_mask = prior_mask if prior_mask is not None else [True, True, True]
        self.prior_dropout_prob = prior_dropout_prob if split == "train" else 0.0
        self.return_metadata = return_metadata
        self.return_foreground_mask = return_foreground_mask
        self.return_availability = return_availability

        self._h5 = None
        self.h5_path = self._resolve_h5_path(root, split)
        if self.h5_path:
            self.backend = "h5"
            self._init_h5_index()
        else:
            self.backend = "npy"
            self._init_legacy_index()

        # 可用性向量：按固定顺序 [t1, t1ce, t2, flair] 构造
        self.modality_order = ["t1", "t1ce", "t2", "flair"]
        self.availability = self._build_availability_vector()

    @staticmethod
    def _resolve_h5_path(root, split):
        candidates = []
        if isinstance(root, str) and root.lower().endswith(".h5") and os.path.isfile(root):
            candidates.append(root)
        candidates.extend([
            os.path.join(root, f"{split}.h5"),
            os.path.join(root, split, f"{split}.h5"),
        ])
        for path in candidates:
            if os.path.isfile(path):
                return path
        return None

    def _build_availability_vector(self):
        """返回长度为 4 的二进制向量，1=observed，0=missing。"""
        vec = []
        for mod in self.modality_order:
            if mod == self.target_mod:
                vec.append(0)
            elif mod in self.source_mods:
                vec.append(1)
            else:
                vec.append(0)
        return np.asarray(vec, dtype=np.float32)

    def _init_h5_index(self):
        with h5py.File(self.h5_path, "r") as h5_file:
            modality_order = h5_file.attrs["modality_order"]
            self.modality_order = [
                m.decode("utf-8") if isinstance(m, bytes) else str(m)
                for m in modality_order
            ]
            self.modality_to_index = {mod: idx for idx, mod in enumerate(self.modality_order)}
            missing = [mod for mod in self.source_mods + [self.target_mod]
                       if mod not in self.modality_to_index]
            if missing:
                raise ValueError(f"Missing modalities in {self.h5_path}: {missing}")
            self.num_samples = int(h5_file["images"].shape[0])
            self.case_ids = [
                item.decode("utf-8") if isinstance(item, bytes) else str(item)
                for item in h5_file["case_id"][:]
            ]
            self.slice_indices = h5_file["slice_idx"][:].astype(np.int32)

    def _init_legacy_index(self):
        self.root_split = os.path.join(self.root, self.split)
        target_dir = os.path.join(self.root_split, self.target_mod)
        if not os.path.isdir(target_dir):
            raise ValueError(
                f"Could not find {self.split}.h5 and legacy target directory "
                f"is missing: {target_dir}"
            )
        self.samples = []
        for fname in sorted(os.listdir(target_dir)):
            if not fname.endswith(".npy"):
                continue
            name_no_ext = fname[:-4]
            parts = name_no_ext.split("_")
            if len(parts) < 3:
                continue
            modality_part = parts[-2]
            if modality_part != self.target_mod:
                continue
            slice_part = parts[-1]
            if not slice_part.startswith("slice"):
                continue
            slice_idx = int(slice_part[5:])
            case_id = "_".join(parts[:-2])
            self.samples.append((case_id, slice_idx))
        self.num_samples = len(self.samples)

    def __len__(self):
        return self.num_samples

    def __del__(self):
        if getattr(self, "_h5", None) is not None:
            try:
                self._h5.close()
            except Exception:
                pass

    def _get_h5(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def get_metadata(self, idx):
        if self.backend == "h5":
            return {
                "case_id": self.case_ids[idx],
                "slice_idx": int(self.slice_indices[idx]),
            }
        case_id, slice_idx = self.samples[idx]
        return {"case_id": case_id, "slice_idx": int(slice_idx)}

    def _load_h5_sample(self, idx):
        h5_file = self._get_h5()
        sample = h5_file["images"][idx].astype(np.float32)  # [C, H, W] in [0, 1]
        cond = np.stack(
            [sample[self.modality_to_index[mod]] for mod in self.source_mods],
            axis=0,
        )
        target = sample[self.modality_to_index[self.target_mod]][np.newaxis, ...]
        return cond, target

    def _load_legacy_slice(self, modality, case_id, slice_idx):
        fname = f"{case_id}_{modality}_slice{slice_idx:03d}.npy"
        path = os.path.join(self.root_split, modality, fname)
        return np.load(path).astype(np.float32)

    def _load_legacy_sample(self, idx):
        case_id, slice_idx = self.samples[idx]
        cond_imgs = [
            self._load_legacy_slice(mod, case_id, slice_idx)
            for mod in self.source_mods
        ]
        cond = np.stack(cond_imgs, axis=0)
        target = self._load_legacy_slice(self.target_mod, case_id, slice_idx)[np.newaxis, ...]
        return cond, target

    def _load_prior(self, case_id, slice_idx, prior_type):
        """加载指定类型的结构先验（brain / edge / tumor）。"""
        # 先验文件路径约定：root/priors/{case_id}_slice{slice_idx:03d}_{prior_type}.npy
        prior_dir = os.path.join(self.root, "priors")
        fname = f"{case_id}_slice{slice_idx:03d}_{prior_type}.npy"
        path = os.path.join(prior_dir, fname)
        if not os.path.isfile(path):
            # 如果先验不存在，返回全零图，避免训练中断
            return np.zeros((1, self.image_size, self.image_size), dtype=np.float32)
        prior = np.load(path).astype(np.float32)
        if prior.ndim == 2:
            prior = prior[np.newaxis, ...]
        return prior

    def _load_structure_priors(self, case_id, slice_idx):
        prior_types = ["brain", "edge", "tumor"]
        priors = []
        for i, ptype in enumerate(prior_types):
            if i < len(self.prior_mask) and self.prior_mask[i]:
                priors.append(self._load_prior(case_id, slice_idx, ptype))
            else:
                priors.append(np.zeros((1, self.image_size, self.image_size), dtype=np.float32))
        priors = np.concatenate(priors, axis=0)  # (3, H, W)

        # 按 prior_dropout_prob 随机丢弃整通道先验
        if self.prior_dropout_prob > 0.0 and self.split == "train":
            for i in range(priors.shape[0]):
                if random.random() < self.prior_dropout_prob:
                    priors[i] = 0.0
        return priors

    def _resize_if_needed(self, cond, target):
        if cond.shape[1:] == (self.image_size, self.image_size):
            return cond, target
        cond_t = torch.from_numpy(cond).unsqueeze(0)
        target_t = torch.from_numpy(target).unsqueeze(0)
        cond_t = F.interpolate(
            cond_t, size=(self.image_size, self.image_size),
            mode="bilinear", align_corners=False,
        )
        target_t = F.interpolate(
            target_t, size=(self.image_size, self.image_size),
            mode="bilinear", align_corners=False,
        )
        return cond_t.squeeze(0).numpy(), target_t.squeeze(0).numpy()

    def _apply_augmentations(self, cond, target):
        if self.augment and random.random() < 0.5:
            cond = np.flip(cond, axis=-1).copy()
            target = np.flip(target, axis=-1).copy()
        return cond, target

    def _apply_modality_dropout(self, cond):
        if self.modality_dropout_prob <= 0.0 or cond.shape[0] <= 1:
            return cond
        keep_mask = np.random.rand(cond.shape[0]) > self.modality_dropout_prob
        if not np.any(keep_mask):
            keep_mask[random.randrange(cond.shape[0])] = True
        dropped = cond.copy()
        dropped[~keep_mask] = 0.0
        return dropped

    def __getitem__(self, idx):
        if self.backend == "h5":
            cond, target = self._load_h5_sample(idx)
            meta = self.get_metadata(idx)
            case_id, slice_idx = meta["case_id"], meta["slice_idx"]
        else:
            cond, target = self._load_legacy_sample(idx)
            case_id, slice_idx = self.samples[idx]

        cond, target = self._resize_if_needed(cond, target)
        cond, target = self._apply_augmentations(cond, target)
        cond = self._apply_modality_dropout(cond)

        # 加载结构先验并拼接到 cond 后面
        if self.use_structure_prior:
            priors = self._load_structure_priors(case_id, slice_idx)
            # 先验尺寸与图像一致，直接拼接
            cond = np.concatenate([cond, priors], axis=0)

        # 归一化到 [-1, 1]（与论文一致：cond 和 target 均线性映射）
        cond = cond * 2.0 - 1.0
        target = target * 2.0 - 1.0

        cond_tensor = torch.tensor(cond, dtype=torch.float32)
        target_tensor = torch.tensor(target, dtype=torch.float32)

        outputs = [cond_tensor, target_tensor]

        if self.return_availability:
            outputs.append(torch.tensor(self.availability, dtype=torch.float32))

        if self.return_foreground_mask:
            # 前景掩膜：基于 target 在原始 [0,1] 域中 > 1e-6 计算
            target_01 = (target + 1.0) / 2.0
            fg = (target_01 > 1e-6).astype(np.float32)
            outputs.append(torch.tensor(fg, dtype=torch.float32))

        if self.return_metadata:
            outputs.append(meta)

        return tuple(outputs) if len(outputs) > 1 else outputs[0]