import os
import numpy as np
from typing import Dict, List, Tuple, Optional
from enum import Enum
import cv2

class ModalityStatus(Enum):
    PRESENT = "present"
    MISSING = "missing"
    LOW_QUALITY = "low_quality"

class ModalityChecker:
    """
    检查四种 MRI 模态的存在性与质量。
    输入：四个模态的文件路径（若存在）或已加载的 numpy 数组。
    输出：每个模态的状态及可用模态列表。
    """
    def __init__(self,
                 t1_path: Optional[str] = None,
                 t1ce_path: Optional[str] = None,
                 t2_path: Optional[str] = None,
                 flair_path: Optional[str] = None,
                 arrays: Optional[Dict[str, np.ndarray]] = None):
        self.paths = {
            't1': t1_path, 't1ce': t1ce_path, 't2': t2_path, 'flair': flair_path
        }
        self.arrays = arrays if arrays else {}
        self.status = {mod: ModalityStatus.MISSING for mod in ['t1', 't1ce', 't2', 'flair']}
        self.quality_scores = {mod: None for mod in ['t1', 't1ce', 't2', 'flair']}

        self._check_existence()
        self._assess_quality()

    def _check_existence(self):
        for mod, path in self.paths.items():
            if path and os.path.exists(path):
                self.status[mod] = ModalityStatus.PRESENT
            elif mod in self.arrays and self.arrays[mod] is not None:
                self.status[mod] = ModalityStatus.PRESENT

    def _assess_quality(self):
        """基于图像统计特性评估质量（低对比度、高噪声等）"""
        for mod in ['t1', 't1ce', 't2', 'flair']:
            if self.status[mod] == ModalityStatus.PRESENT:
                img = self._load_array(mod)
                score = self._compute_quality_score(img)
                self.quality_scores[mod] = score
                if score < 0.3:   # 阈值可调
                    self.status[mod] = ModalityStatus.LOW_QUALITY

    def _load_array(self, mod: str) -> np.ndarray:
        if mod in self.arrays:
            return self.arrays[mod]
        path = self.paths[mod]
        return np.load(path).astype(np.float32)

    def _compute_quality_score(self, img: np.ndarray) -> float:
        """返回 0-1 质量分，分数越高质量越好"""
        # 归一化到 [0,1] 便于计算
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        # 1. 对比度（标准差）
        contrast = np.std(img)
        contrast_score = np.clip(contrast / 0.3, 0, 1)   # 经验值
        # 2. 信噪比估计（高频能量占比）
        grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        edge_energy = np.mean(grad_x**2 + grad_y**2)
        snr_score = np.clip(edge_energy / 0.01, 0, 1)
        # 3. 熵
        hist, _ = np.histogram(img, bins=50, range=(0,1), density=True)
        hist = hist[hist>0]
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        entropy_score = np.clip(entropy / 6.0, 0, 1)
        # 综合得分
        score = 0.4 * contrast_score + 0.3 * snr_score + 0.3 * entropy_score
        return float(score)

    def get_available_modalities(self) -> List[str]:
        """返回可用的模态列表（包括低质量但仍可用的）"""
        return [mod for mod, stat in self.status.items()
                if stat in (ModalityStatus.PRESENT, ModalityStatus.LOW_QUALITY)]

    def get_high_quality_modalities(self) -> List[str]:
        """返回高质量模态列表"""
        return [mod for mod, stat in self.status.items() if stat == ModalityStatus.PRESENT]

    def get_status_dict(self) -> Dict[str, str]:
        return {mod: stat.value for mod, stat in self.status.items()}