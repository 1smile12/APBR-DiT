import numpy as np
from scipy.ndimage import distance_transform_edt

def dice_coefficient(pred, target, smooth=1e-6):
    intersection = (pred & target).sum()
    union = pred.sum() + target.sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return (2.0 * intersection + smooth) / (union + smooth)

def hausdorff95(pred, target, spacing=(1,1,1)):
    """
    计算 95% Hausdorff 距离，使用 scipy 的距离变换。
    """
    if pred.sum() == 0 or target.sum() == 0:
        return np.inf
    # 获取表面体素
    pred_surface = pred & ~np.binary_erosion(pred, np.ones((3,3,3)))
    target_surface = target & ~np.binary_erosion(target, np.ones((3,3,3)))
    if pred_surface.sum() == 0 or target_surface.sum() == 0:
        return np.inf
    # 计算距离变换
    dt = distance_transform_edt(~target_surface, sampling=spacing)
    distances = dt[pred_surface]
    if len(distances) == 0:
        return np.inf
    return np.percentile(distances, 95)

def compute_volumetric_metrics(pred, gt, spacing=(1,1,1)):
    """
    输入: pred, gt 为二值掩膜 (D,H,W) bool
    返回: dice, hd95
    """
    dice = dice_coefficient(pred, gt)
    hd = hausdorff95(pred, gt, spacing)
    return dice, hd

def extract_regions(seg):
    """
    从分割标签 (0:背景, 1:坏死, 2:水肿, 3:增强) 提取 WT, TC, ET 二值掩膜
    WT = 1∪2∪3, TC = 1∪3, ET = 3
    """
    wt = (seg >= 1) & (seg <= 3)
    tc = (seg == 1) | (seg == 3)
    et = (seg == 3)
    return {'WT': wt, 'TC': tc, 'ET': et}