# completion_modules/downstream_recovery.py
import os
import sys

# 把 segment 目录加入 sys.path，使 segnet_model 可被导入
_SEGMENT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "segment"
)
if _SEGMENT_DIR not in sys.path:
    sys.path.insert(0, _SEGMENT_DIR)

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.spatial import KDTree

from segnet_model import LightUNet, DoubleConv   # 现在可以正常导入

from .utils import resize_image, normalize_to_01


class BraTSSegmenter:
    """
    轻量级肿瘤分割器。
    支持加载完整的模型对象或仅state_dict。
    """
    def __init__(self, model_path: Optional[str] = None, device: torch.device = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        if model_path and os.path.exists(model_path):
            try:
                self.model = torch.load(model_path, map_location=self.device)
                self.model.eval()
            except ModuleNotFoundError as e:
                print(f"Direct loading failed: {e}. Attempting to load state_dict into a new model.")
                self.model = LightUNet(in_channels=4, num_classes=4).to(self.device)
                state_dict = torch.load(model_path, map_location=self.device)
                if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                    state_dict = state_dict['state_dict']
                self.model.load_state_dict(state_dict)
                self.model.eval()
        else:
            self.model = None

    def predict(self, modalities: Dict[str, np.ndarray]) -> np.ndarray:
        """
        输入四种模态的字典（已归一化到 [0,1]），输出分割 mask (H,W) 整数标签。
        0: 背景, 1: 坏死核心, 2: 水肿, 3: 增强肿瘤
        """
        if self.model is not None:
            order = ['t1', 't1ce', 't2', 'flair']
            imgs = []
            for mod in order:
                if mod in modalities:
                    arr = modalities[mod]
                else:
                    arr = np.zeros_like(list(modalities.values())[0])
                if arr.ndim == 2:
                    arr = arr[np.newaxis, ...]
                imgs.append(arr)
            img = np.concatenate(imgs, axis=0)  # (4, H, W)
            img = torch.from_numpy(img).float().unsqueeze(0).to(self.device)
            self.model.eval()
            with torch.no_grad():
                logits = self.model(img)
                pred = logits.argmax(dim=1).cpu().numpy().squeeze(0)
            return pred.astype(np.uint8)
        else:
            # 演示：基于 FLAIR 和 T1CE 的简单阈值分割
            mask = np.zeros(list(modalities.values())[0].shape, dtype=np.uint8)
            if 'flair' in modalities:
                flair = modalities['flair']
                mask[(flair > 0.7) & (flair <= 0.9)] = 2
                mask[flair > 0.9] = 1
            if 't1ce' in modalities:
                t1ce = modalities['t1ce']
                mask[t1ce > 0.85] = 3
            return mask


class SegmentationRecoveryAnalyzer:
    """
    比较补齐前（仅用可用模态）与补齐后（完整四模态）的分割性能差异。
    支持 Dice 和 HD95 指标。
    """
    def __init__(self, segmenter: BraTSSegmenter):
        self.segmenter = segmenter

    @staticmethod
    def compute_dice(pred: np.ndarray, gt: np.ndarray, label: int) -> float:
        p = (pred == label)
        g = (gt == label)
        intersection = np.logical_and(p, g).sum()
        if p.sum() + g.sum() == 0:
            return 1.0
        return 2.0 * intersection / (p.sum() + g.sum())

    @staticmethod
    def compute_hd95(pred: np.ndarray, gt: np.ndarray, label: int, spacing: Tuple[float, float] = (1.0, 1.0)) -> float:
        """
        计算两个二值掩膜之间的95% Hausdorff距离。
        """
        p = (pred == label)
        g = (gt == label)
        if not np.any(p) or not np.any(g):
            return float('inf')  # 无前景时距离无穷大

        # 获取前景点坐标
        pts_p = np.argwhere(p)
        pts_g = np.argwhere(g)
        # 应用spacing缩放
        pts_p = pts_p * np.array(spacing)
        pts_g = pts_g * np.array(spacing)

        # 计算双向距离
        tree_p = KDTree(pts_p)
        tree_g = KDTree(pts_g)

        # 从p到g的距离
        dist_p2g, _ = tree_p.query(pts_g)
        # 从g到p的距离
        dist_g2p, _ = tree_g.query(pts_p)

        # 取95百分位数（双向对称）
        all_dist = np.concatenate([dist_p2g, dist_g2p])
        if len(all_dist) == 0:
            return float('inf')
        return float(np.percentile(all_dist, 95))

    def analyze_recovery(self,
                         available_modalities: Dict[str, np.ndarray],
                         completed_modality: np.ndarray,
                         target_modality_name: str,
                         ground_truth_seg: Optional[np.ndarray] = None,
                         spacing: Tuple[float, float] = (1.0, 1.0)) -> Dict:
        """
        比较补齐前后的分割结果。
        ground_truth_seg: 如果有真实分割标签，可计算 Dice 和 HD95。
        """
        pre_dict = {k: v for k, v in available_modalities.items()}
        pre_dict[target_modality_name] = np.zeros_like(completed_modality)
        post_dict = {**available_modalities, target_modality_name: completed_modality}

        pre_seg = self.segmenter.predict(pre_dict)
        post_seg = self.segmenter.predict(post_dict)

        result = {
            "pre_segmentation": pre_seg,
            "post_segmentation": post_seg,
            "difference_map": (post_seg != pre_seg).astype(np.uint8)
        }

        if ground_truth_seg is not None:
            # 肿瘤区域定义: WT=1+2+3, TC=1+3, ET=3
            regions = {
                'WT': [1, 2, 3],
                'TC': [1, 3],
                'ET': [3]
            }
            dice_pre = {}
            dice_post = {}
            hd95_pre = {}
            hd95_post = {}
            for region_name, labels in regions.items():
                # 合并标签
                pred_region = np.isin(pre_seg, labels).astype(np.uint8)
                gt_region = np.isin(ground_truth_seg, labels).astype(np.uint8)
                # Dice
                dice_pre[region_name] = self.compute_dice(pred_region, gt_region, 1)  # 标签1代表前景
                # 注意：compute_dice expects binary, but we can adapt by using binary masks directly
                # 重新实现或改造，这里我们直接计算Dice:
                p = (pred_region == 1)
                g = (gt_region == 1)
                inter = (p & g).sum()
                if p.sum() + g.sum() == 0:
                    d = 1.0
                else:
                    d = 2.0 * inter / (p.sum() + g.sum())
                dice_pre[region_name] = d

                # HD95
                hd95_pre[region_name] = self.compute_hd95(pred_region, gt_region, 1, spacing)

                # 同理 post
                post_region = np.isin(post_seg, labels).astype(np.uint8)
                p_post = (post_region == 1)
                inter_post = (p_post & g).sum()
                if p_post.sum() + g.sum() == 0:
                    d_post = 1.0
                else:
                    d_post = 2.0 * inter_post / (p_post.sum() + g.sum())
                dice_post[region_name] = d_post
                hd95_post[region_name] = self.compute_hd95(post_region, gt_region, 1, spacing)

            result.update({
                "dice_pre": dice_pre,
                "dice_post": dice_post,
                "dice_improvement": {k: dice_post[k] - dice_pre[k] for k in dice_pre},
                "hd95_pre": hd95_pre,
                "hd95_post": hd95_post,
                "hd95_improvement": {k: hd95_pre[k] - hd95_post[k] for k in hd95_pre}  # 负值表示改善
            })
        return result