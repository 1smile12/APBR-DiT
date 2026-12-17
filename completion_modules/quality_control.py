from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .availability_prompt_diffusion import AvailabilityAwareDiffusionSampler
from .input_checker import ModalityChecker
from .utils import resize_image


@dataclass
class QualityReport:
    pixel_uncertainty_map: np.ndarray
    case_confidence_score: float
    recommendation: str
    details: Dict[str, float]


class QualityController:
    """Estimate uncertainty and overall confidence for a generated modality."""

    def __init__(self, sampler: AvailabilityAwareDiffusionSampler):
        self.sampler = sampler
        self.device = sampler.device
        self.learn_sigma = sampler.learn_sigma

    def compute_uncertainty(
            self,
            available_arrays: Dict[str, np.ndarray],
            generated: np.ndarray,
            quality_scores: Optional[Dict[str, float]] = None,
            num_samples: int = 5,
    ) -> np.ndarray:
        del generated
        samples = []
        for offset in range(num_samples):
            pred = self.sampler.sample_target_modality(
                available_arrays,
                quality_scores=quality_scores,
                seed=42 + offset,
                progress=False,
            )
            samples.append(pred)
        samples = np.stack(samples, axis=0)
        uncertainty = np.std(samples, axis=0)
        return (uncertainty - uncertainty.min()) / (uncertainty.max() - uncertainty.min() + 1e-8)

    def assess_case_confidence(
        self,
        available_arrays: Dict[str, np.ndarray],
        generated: np.ndarray,
        uncertainty_map: Optional[np.ndarray] = None,
    ) -> float:
        checker = ModalityChecker(arrays=available_arrays)
        checker._assess_quality()
        quality_scores = [
            checker.quality_scores[mod]
            for mod in available_arrays
            if checker.quality_scores[mod] is not None
        ]
        input_quality = float(np.mean(quality_scores)) if quality_scores else 0.0

        if "t1" in available_arrays:
            ref = available_arrays["t1"]
        elif "flair" in available_arrays:
            ref = available_arrays["flair"]
        else:
            ref = next(iter(available_arrays.values()))
        ref = resize_image(ref, generated.shape)

        from scipy.ndimage import sobel

        grad_gen_x = sobel(generated, axis=1)
        grad_gen_y = sobel(generated, axis=0)
        grad_ref_x = sobel(ref, axis=1)
        grad_ref_y = sobel(ref, axis=0)
        grad_corr_x = np.corrcoef(grad_gen_x.flat, grad_ref_x.flat)[0, 1]
        grad_corr_y = np.corrcoef(grad_gen_y.flat, grad_ref_y.flat)[0, 1]
        grad_corr = float(np.nan_to_num(0.5 * grad_corr_x + 0.5 * grad_corr_y, nan=0.0))
        grad_corr = max(0.0, grad_corr)

        if uncertainty_map is None:
            uncertainty_map = self.compute_uncertainty(available_arrays, generated, num_samples=3)
        uncertainty_penalty = 1.0 - float(np.mean(uncertainty_map))

        confidence = 0.4 * input_quality + 0.3 * grad_corr + 0.3 * uncertainty_penalty
        return float(np.clip(confidence, 0.0, 1.0))

    def generate_report(
        self,
        available_arrays: Dict[str, np.ndarray],
        generated: np.ndarray,
    ) -> QualityReport:
        uncertainty = self.compute_uncertainty(available_arrays, generated)
        confidence = self.assess_case_confidence(available_arrays, generated, uncertainty)

        if confidence > 0.7:
            recommendation = "High (>0.7); not for clinical use."
        elif confidence > 0.4:
            recommendation = "Intermediate (0.4–0.7); requires research review."
        else:
            recommendation = "Low (≤0.4); not validated."

        details = {
            "mean_uncertainty": float(np.mean(uncertainty)),
            "input_quality": self._compute_input_quality(available_arrays),
        }
        return QualityReport(
            pixel_uncertainty_map=uncertainty,
            case_confidence_score=confidence,
            recommendation=recommendation,
            details=details,
        )

    def _compute_input_quality(self, available_arrays: Dict[str, np.ndarray]) -> float:
        checker = ModalityChecker(arrays=available_arrays)
        checker._assess_quality()
        scores = [checker.quality_scores[mod] for mod in available_arrays if checker.quality_scores[mod] is not None]
        return float(np.mean(scores)) if scores else 0.0
