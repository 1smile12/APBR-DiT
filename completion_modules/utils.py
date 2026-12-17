import numpy as np
import torch
from typing import Optional, Tuple
import cv2


def extract_patient_id(case_id: str) -> str:
    parts = case_id.replace(".", "_").split("-")
    if len(parts) >= 3:
        return "-".join(parts[:3])
    return case_id


def normalize_to_01(img: np.ndarray, percentiles: Tuple[float, float] = (0.5, 99.5)) -> np.ndarray:
    low, high = np.percentile(img, percentiles)
    img = np.clip(img, low, high)
    img_min, img_max = img.min(), img.max()
    if img_max - img_min > 1e-6:
        img = (img - img_min) / (img_max - img_min)
    else:
        img = np.zeros_like(img)
    return img.astype(np.float32)


def normalize_to_11(img: np.ndarray) -> np.ndarray:
    return img * 2.0 - 1.0


def resize_image(img: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    if img.shape == target_size:
        return img
    return cv2.resize(img, target_size[::-1], interpolation=cv2.INTER_LINEAR)


def compute_brain_mask(img: np.ndarray, threshold_ratio: float = 0.05) -> np.ndarray:
    from skimage.filters import threshold_otsu
    from skimage.morphology import binary_closing, binary_opening, disk
    thresh = threshold_otsu(img)
    mask = img > thresh * threshold_ratio
    mask = binary_opening(mask, disk(2))
    mask = binary_closing(mask, disk(5))
    return mask.astype(np.uint8)


def load_npy_as_tensor(path: str, device: torch.device) -> torch.Tensor:
    arr = np.load(path).astype(np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, np.newaxis, ...]
    elif arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    return torch.from_numpy(arr).to(device)


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    img = tensor.detach().cpu().numpy()
    if img.ndim == 4:
        img = img[0, 0]
    elif img.ndim == 3:
        img = img[0]
    return img