import warnings
from typing import Dict, Optional, List

import numpy as np
import torch

from diffusion import create_diffusion
from models import DiT_models

from .structure_prior import StructurePriorExtractor
from .utils import normalize_to_11, resize_image


class AvailabilityAwareDiffusionSampler:
    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[torch.device] = None,
        use_structure_prior: bool = False,
        quality_decay_factor: float = 0.3,
        prior_mask: Optional[List[bool]] = None,
        use_availability_prompt: bool = True,
        fixed_condition_channels: bool = False,
        override_missing_modality: Optional[str] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = checkpoint_path
        self.quality_decay_factor = quality_decay_factor
        self.use_structure_prior = use_structure_prior
        self.prior_mask = prior_mask if prior_mask is not None else [True, True, True]
        assert len(self.prior_mask) == 3
        self.use_availability_prompt = use_availability_prompt
        self.fixed_condition_channels = fixed_condition_channels

        self._load_model(checkpoint_path)
        self.modality_order = ["t1", "t1ce", "t2", "flair"]
        self.missing_modality = override_missing_modality or self.target_mod

    def _load_model(self, ckpt_path: str):
        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model_args = checkpoint["args"]
        state_dict = checkpoint["ema"]

        self.source_mods = [
            item.strip() for item in self.model_args.source_modalities.split(",") if item.strip()
        ]
        self.target_mod = self.model_args.target_modality
        self.image_size = self.model_args.image_size
        self.learn_sigma = getattr(self.model_args, "learn_sigma", False)
        self.sampling_steps = 250
        self.model_in_channels = state_dict["x_embedder.proj.weight"].shape[1]

        use_fmd = getattr(self.model_args, "use_fmd", False)
        fmd_kwargs = None
        if use_fmd:
            fmd_kwargs = {
                "hidden_dim": getattr(self.model_args, "fmd_hidden_dim", 64),
                "num_res_blocks": getattr(self.model_args, "fmd_res_blocks", 2),
            }

        use_recur_boundary = getattr(self.model_args, "use_recur_boundary", False)
        recur_boundary_layers = getattr(self.model_args, "recur_boundary_layers", 3)
        recur_boundary_internal_dim = getattr(self.model_args, "recur_boundary_internal_dim", 128)
        recur_boundary_window_size = getattr(self.model_args, "recur_boundary_window_size", 7)

        self.model = DiT_models[self.model_args.model](
            input_size=self.image_size,
            cond_channels=7,  # 4 模态 + 3 结构先验
            target_channels=1,
            out_channels=1,
            learn_sigma=self.learn_sigma,
            use_fmd=use_fmd,
            fmd_kwargs=fmd_kwargs,
            use_recur_boundary=use_recur_boundary,
            recur_boundary_layers=recur_boundary_layers,
            recur_boundary_internal_dim=recur_boundary_internal_dim,
            recur_boundary_window_size=recur_boundary_window_size,
            use_availability_prompt=self.use_availability_prompt,
        ).to(self.device)

        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.audit_info = self.model.audit()
        print("Loaded model audit:", self.audit_info)

        self.diffusion = create_diffusion(str(self.sampling_steps), learn_sigma=self.learn_sigma)

    def set_sampling_steps(self, steps: int):
        self.sampling_steps = steps
        self.diffusion = create_diffusion(str(steps), learn_sigma=self.learn_sigma)

    def _build_condition_input(
        self,
        available_arrays: Dict[str, np.ndarray],
        quality_scores: Optional[Dict[str, float]] = None,
        prior_tensor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.fixed_condition_channels:
            cond_channels = []
            for mod in self.modality_order:
                if mod == self.missing_modality:
                    cond_channels.append(np.zeros((self.image_size, self.image_size), dtype=np.float32))
                elif mod in available_arrays:
                    img = resize_image(available_arrays[mod], (self.image_size, self.image_size))
                    img_norm = normalize_to_11(img)
                    if quality_scores and mod in quality_scores and quality_scores[mod] < 0.3:
                        img_norm = img_norm * self.quality_decay_factor
                    cond_channels.append(img_norm)
                else:
                    cond_channels.append(np.zeros((self.image_size, self.image_size), dtype=np.float32))
            cond = np.stack(cond_channels, axis=0)
        else:
            assert self.target_mod not in available_arrays, (
                f"Target modality {self.target_mod} must not be in available_arrays"
            )
            cond_channels = []
            for mod in self.source_mods:
                if mod in available_arrays:
                    img = resize_image(available_arrays[mod], (self.image_size, self.image_size))
                    img_norm = normalize_to_11(img)
                    if quality_scores and mod in quality_scores and quality_scores[mod] < 0.3:
                        img_norm = img_norm * self.quality_decay_factor
                    cond_channels.append(img_norm)
                else:
                    cond_channels.append(np.zeros((self.image_size, self.image_size), dtype=np.float32))
            cond = np.stack(cond_channels, axis=0)

        if self.use_structure_prior and prior_tensor is not None:
            prior_np = prior_tensor.squeeze(0).cpu().numpy()
            mask_arr = np.array(self.prior_mask, dtype=np.float32).reshape(-1, 1, 1)
            prior_np = prior_np * mask_arr
            cond = np.concatenate([cond, prior_np], axis=0)

        return torch.from_numpy(cond).unsqueeze(0).to(self.device)

    def sample_target_modality(
        self,
        available_arrays: Dict[str, np.ndarray],
        quality_scores: Optional[Dict[str, float]] = None,
        seed: int = 42,
        progress: bool = True,
        prior_mask: Optional[List[bool]] = None,
        override_missing_modality: Optional[str] = None,
    ) -> np.ndarray:
        if override_missing_modality is not None:
            self.missing_modality = override_missing_modality

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        if prior_mask is not None:
            self.prior_mask = prior_mask

        prior_tensor = None
        if self.use_structure_prior:
            extractor = StructurePriorExtractor(
                available_arrays,
                (self.image_size, self.image_size),
                missing_target=self.missing_modality,
                enabled_priors=["mask", "edge", "tumor"],
            )
            prior_tensor = extractor.get_prior_tensor(self.device, mask=self.prior_mask)

        cond = self._build_condition_input(available_arrays, quality_scores, prior_tensor)
        shape = (1, 1, self.image_size, self.image_size)
        z = torch.randn(shape, device=self.device)

        if self.use_availability_prompt:
            avail = torch.zeros(1, 4, device=self.device)
            for i, m in enumerate(self.modality_order):
                if m != self.missing_modality:
                    avail[0, i] = 1.0
        else:
            avail = None

        def model_fn(x, t):
            # x: (B, 1, H, W) 噪声目标
            cond_batch = cond.expand(x.shape[0], -1, -1, -1)  # (B, 7, H, W)
            # 可用性向量扩展到 batch
            avail_batch = None
            if avail is not None:
                avail_batch = avail.expand(x.shape[0], -1)
            return self.model(cond_batch, x, t, availability=avail_batch)

        samples = self.diffusion.p_sample_loop(
            model_fn,
            shape,
            z,
            clip_denoised=False,
            progress=progress,
            device=self.device,
        )

        pred = torch.clamp((samples[0, 0] + 1) / 2.0, 0.0, 1.0)
        return pred.cpu().numpy()