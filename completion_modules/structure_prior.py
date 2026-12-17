import numpy as np
import cv2
from skimage import measure, morphology
from typing import Dict, Tuple, Optional, List
import torch


class StructurePriorExtractor:
    def __init__(
        self,
        modalities: Dict[str, np.ndarray],
        target_size: Tuple[int, int] = (256, 256),
        missing_target: Optional[str] = None,
        enabled_priors: Optional[List[str]] = None,
    ):
        # 严格移除目标模态，确保先验仅从观测模态提取
        self.modalities = {k: v for k, v in modalities.items() if k != missing_target}
        self.target_size = target_size
        self.missing_target = missing_target
        self.enabled_priors = enabled_priors or ['mask', 'edge', 'tumor']
        self._resize_if_needed()

    def _resize_if_needed(self):
        for mod, img in self.modalities.items():
            if img.shape != self.target_size:
                self.modalities[mod] = cv2.resize(img, self.target_size[::-1], interpolation=cv2.INTER_LINEAR)

    def extract_brain_mask(self) -> np.ndarray:
        if 'mask' not in self.enabled_priors:
            return np.zeros(self.target_size, dtype=np.uint8)
        if 't2' in self.modalities:
            ref = self.modalities['t2']
        elif 'flair' in self.modalities:
            ref = self.modalities['flair']
        else:
            ref = next(iter(self.modalities.values()))
        from skimage.filters import threshold_otsu
        thresh = threshold_otsu(ref)
        mask = ref > thresh * 0.1
        mask = morphology.binary_opening(mask, morphology.disk(2))
        mask = morphology.binary_closing(mask, morphology.disk(5))
        labels = measure.label(mask)
        if labels.max() > 0:
            largest = np.argmax(np.bincount(labels.flat)[1:]) + 1
            mask = (labels == largest)
        return mask.astype(np.uint8)

    def extract_edges(self) -> np.ndarray:
        if 'edge' not in self.enabled_priors:
            return np.zeros(self.target_size, dtype=np.float32)
        if 't1ce' in self.modalities:
            img = self.modalities['t1ce']
        elif 't1' in self.modalities:
            img = self.modalities['t1']
        else:
            img = next(iter(self.modalities.values()))
        img_uint8 = (img * 255).astype(np.uint8)
        edges = cv2.Canny(img_uint8, 50, 150)
        return edges.astype(np.float32) / 255.0

    def extract_tumor_roi(self) -> np.ndarray:
        if 'tumor' not in self.enabled_priors:
            return np.zeros(self.target_size, dtype=np.float32)
        roi = np.zeros(self.target_size, dtype=np.float32)
        available = list(self.modalities.keys())

        if self.missing_target == 't1ce':
            if 'flair' in available:
                flair = self.modalities['flair']
                thresh = np.percentile(flair, 80)
                roi += (flair > thresh).astype(np.float32) * 0.6
            if 't2' in available:
                t2 = self.modalities['t2']
                thresh = np.percentile(t2, 85)
                roi += (t2 > thresh).astype(np.float32) * 0.4
            if 'flair' not in available and 't2' not in available and 't1' in available:
                t1 = self.modalities['t1']
                thresh = np.percentile(t1, 90)
                roi += (t1 > thresh).astype(np.float32) * 0.5
        elif self.missing_target == 'flair':
            if 't1ce' in available:
                t1ce = self.modalities['t1ce']
                thresh = np.percentile(t1ce, 85)
                roi += (t1ce > thresh).astype(np.float32) * 0.6
            if 't2' in available:
                t2 = self.modalities['t2']
                thresh = np.percentile(t2, 85)
                roi += (t2 > thresh).astype(np.float32) * 0.4
            if 't1ce' not in available and 't2' not in available and 't1' in available:
                t1 = self.modalities['t1']
                thresh = np.percentile(t1, 90)
                roi += (t1 > thresh).astype(np.float32) * 0.5
        else:
            if 'flair' in available:
                flair = self.modalities['flair']
                thresh = np.percentile(flair, 80)
                roi += (flair > thresh).astype(np.float32) * 0.6
            if 't1ce' in available:
                t1ce = self.modalities['t1ce']
                thresh = np.percentile(t1ce, 85)
                roi += (t1ce > thresh).astype(np.float32) * 0.4
            if 'flair' not in available and 't1ce' not in available:
                if 't2' in available:
                    t2 = self.modalities['t2']
                    thresh = np.percentile(t2, 85)
                    roi += (t2 > thresh).astype(np.float32) * 0.7
                elif 't1' in available:
                    t1 = self.modalities['t1']
                    thresh = np.percentile(t1, 90)
                    roi += (t1 > thresh).astype(np.float32) * 0.5
        roi = np.clip(roi, 0, 1)
        roi = cv2.GaussianBlur(roi, (5, 5), 1.0)
        return roi

    def get_prior_tensor(self, device: torch.device, mask: Optional[List[bool]] = None) -> torch.Tensor:
        mask_bool = [True, True, True] if mask is None else mask
        assert len(mask_bool) == 3
        prior_list = []
        for func, keep in zip([self.extract_brain_mask, self.extract_edges, self.extract_tumor_roi], mask_bool):
            arr = func() if keep else np.zeros(self.target_size, dtype=np.float32)
            prior_list.append(arr.astype(np.float32))
        prior = np.stack(prior_list, axis=0)
        return torch.from_numpy(prior).unsqueeze(0).to(device).float()