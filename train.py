# train.py
import argparse
import logging
import math
import os
import random
from collections import OrderedDict
from copy import deepcopy
from glob import glob
from time import time

import numpy as np
import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from diffusion import create_diffusion
from models import DiT_models
from mri_dataset import MRIComplementDataset

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

MODALITY_ORDER = ['t1', 't1ce', 't2', 'flair']


# -------------------------------
# 把数据集返回的 cond 组织成论文要求的 7 通道
# -------------------------------
def ensure_seven_channel_cond(cond, source_mods, target_mod,
                              use_structure_prior):
    expected = 4 + (3 if use_structure_prior else 0)
    if cond.shape[1] == expected:
        return cond

    n_src = len(source_mods)
    mod_channels = []
    for m in MODALITY_ORDER:
        if m == target_mod:
            mod_channels.append(torch.zeros_like(cond[:, 0:1]))
        else:
            idx = source_mods.index(m)
            mod_channels.append(cond[:, idx:idx + 1])
    mod_channels = torch.cat(mod_channels, dim=1)

    if use_structure_prior:
        priors = cond[:, n_src:n_src + 3]
        return torch.cat([mod_channels, priors], dim=1)
    return mod_channels


# -------------------------------
# 根据 target_mod 构造 4 维 availability 向量
# 顺序固定为 [T1, T1CE, T2, FLAIR]，缺失位置为 0，其余为 1
# -------------------------------
def build_availability_vector(target_mod, batch_size, device):
    avail = torch.ones(4, dtype=torch.float32, device=device)
    if target_mod in MODALITY_ORDER:
        avail[MODALITY_ORDER.index(target_mod)] = 0.0
    return avail.unsqueeze(0).expand(batch_size, -1).contiguous()


# -------------------------------
# EMA / DDP / torch.compile / 日志
# -------------------------------
@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    for param in model.parameters():
        param.requires_grad = flag


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


def create_logger(logging_dir=None):
    logger = logging.getLogger("dit_mri_train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    if is_main_process():
        formatter = logging.Formatter(
            "[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
        if logging_dir is not None:
            file_handler = logging.FileHandler(
                os.path.join(logging_dir, "log.txt")
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
    else:
        logger.addHandler(logging.NullHandler())
    return logger


# -------------------------------
# 参数解析辅助
# -------------------------------
def parse_modalities(modalities):
    return [item.strip().lower() for item in modalities.split(",")
            if item.strip()]


def parse_fixed_prior_mask(mask_str):
    if mask_str is None:
        return None
    values = [x.strip() for x in mask_str.split(",") if x.strip() != ""]
    if len(values) != 3:
        raise ValueError(
            "--fixed-prior-mask must contain exactly 3 comma-separated "
            "values, e.g., '1,0,0'."
        )
    return [bool(int(v)) for v in values]


def resolve_device():
    if "WORLD_SIZE" in os.environ:
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed training requires CUDA.")
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = rank % torch.cuda.device_count()
        torch.cuda.set_device(device)
        return True, rank, world_size, torch.device("cuda", device)
    return (
        False,
        0,
        1,
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )


def resolve_experiment_dirs(args):
    if args.resume:
        checkpoint_dir = os.path.dirname(args.resume)
        if os.path.basename(checkpoint_dir) == "checkpoints":
            experiment_dir = os.path.dirname(checkpoint_dir)
        else:
            experiment_dir = checkpoint_dir
        checkpoint_dir = os.path.join(experiment_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)
        return experiment_dir, checkpoint_dir

    os.makedirs(args.results_dir, exist_ok=True)
    experiment_index = len(glob(os.path.join(args.results_dir, "*")))
    model_string_name = args.model.replace("/", "-")
    experiment_dir = os.path.join(
        args.results_dir, f"{experiment_index:03d}-{model_string_name}"
    )
    checkpoint_dir = os.path.join(experiment_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    return experiment_dir, checkpoint_dir


# -------------------------------
# Resume 健康检查
# -------------------------------
def check_tensor_dict_health(state_dict, name, sample_limit=5):
    bad = []
    if not isinstance(state_dict, dict):
        return True, []
    for k, v in state_dict.items():
        if torch.is_tensor(v) and v.is_floating_point():
            if not torch.isfinite(v).all():
                bad.append(k)
                if len(bad) >= sample_limit:
                    break
    if bad:
        print(f"[Health] {name}: non-finite tensors, e.g. {bad}")
        return False, bad
    print(f"[Health] {name}: OK")
    return True, []


def check_optimizer_health(opt_state):
    if not isinstance(opt_state, dict):
        return True
    for _, v in opt_state.get("state", {}).items():
        if isinstance(v, dict):
            for _, vv in v.items():
                if torch.is_tensor(vv) and vv.is_floating_point():
                    if not torch.isfinite(vv).all():
                        return False
    return True


def backup_if_exists(path, tag="backup"):
    if not os.path.exists(path):
        return None
    ts = time.strftime("%Y%m%d_%H%M%S")
    root, ext = os.path.splitext(path)
    backup_path = f"{root}_{tag}_{ts}{ext}"
    os.rename(path, backup_path)
    print(f"[Backup] {path} -> {backup_path}")
    return backup_path


def load_resume_state(path, device, force_fresh=False):
    state = torch.load(path, map_location=device, weights_only=False)
    model_ok, _ = check_tensor_dict_health(
        state.get("model", {}), "model"
    )
    ema_ok, _ = check_tensor_dict_health(state.get("ema", {}), "ema")
    opt_ok = check_optimizer_health(state.get("opt", {}))
    print(f"[Health] optimizer: {'OK' if opt_ok else 'non-finite'}")
    if model_ok and ema_ok and opt_ok:
        return state, True
    if force_fresh:
        backup_if_exists(path, tag="broken")
        print("[Fresh] broken checkpoint backed up; training from scratch.")
        return None, False
    raise RuntimeError(
        f"Checkpoint {path} contains non-finite values; refusing to "
        f"resume. Use --force-fresh to back it up and train from scratch, "
        f"or pick an earlier checkpoint."
    )


# ============================================================================
# unwrap_model 同时解 DDP 与 torch.compile 的 _orig_mod 包装
# ============================================================================
def unwrap_model(model):
    if isinstance(model, DDP):
        model = model.module
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def get_model_state_dict(model):
    return unwrap_model(model).state_dict()


def load_model_state_dict(model, state_dict):
    unwrap_model(model).load_state_dict(state_dict)


# ============================================================================
# MRIComplementDataset 实际签名使用 source_mods / target_mod
# ============================================================================
def make_dataset(root, split, args, source_mods, target_mod,
                 dataset_prior_mask, dataset_prior_dropout,
                 modality_dropout_prob, augment):
    return MRIComplementDataset(
        root=root,
        source_mods=source_mods,
        target_mod=target_mod,
        image_size=args.input_size,
        split=split,
        augment=augment,
        modality_dropout_prob=modality_dropout_prob,
        missing_modality=target_mod,
        use_structure_prior=args.use_structure_prior,
        prior_mask=dataset_prior_mask,
        prior_dropout_prob=dataset_prior_dropout,
    )


def build_lr_lambda(warmup_steps, total_steps, min_lr_ratio):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(
            1, total_steps - warmup_steps
        )
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine
    return lr_lambda


def set_optimizer_lr(opt, base_lr, scale):
    lr = base_lr * scale
    for group in opt.param_groups:
        group["lr"] = lr
    return lr


# -------------------------------
# Checkpoint
# -------------------------------
def save_checkpoint(path, model, ema, opt, scaler, args,
                    epoch, train_steps, best_val, is_distributed):
    checkpoint = {
        "model": get_model_state_dict(model),
        "ema": ema.state_dict(),
        "opt": opt.state_dict(),
        "scaler": scaler.state_dict(),
        "args": args,
        "epoch": epoch,
        "train_steps": train_steps,
        "best_val": best_val,
    }
    torch.save(checkpoint, path)


# -------------------------------
# 主函数
# -------------------------------
def main(args):
    is_distributed, rank, world_size, device = resolve_device()
    use_amp = args.use_amp and torch.cuda.is_available()
    if args.amp_dtype == "off":
        use_amp = False
        amp_dtype = torch.float32
        use_scaler = False
    elif args.amp_dtype == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 requested but not supported on this GPU.")
        amp_dtype = torch.bfloat16
        use_scaler = False
    else:
        amp_dtype = torch.float16
        use_scaler = use_amp

    seed = args.global_seed * world_size + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if args.batch_size is not None:
        per_gpu_batch_size = args.batch_size
    else:
        if args.global_batch_size % world_size != 0:
            raise ValueError(
                "global_batch_size must be divisible by world_size"
            )
        per_gpu_batch_size = args.global_batch_size // world_size

    effective_batch_size = (
        per_gpu_batch_size * world_size * args.grad_accum_steps
    )
    experiment_dir, checkpoint_dir = resolve_experiment_dirs(args)
    logger = create_logger(experiment_dir if is_main_process() else None)

    if is_main_process():
        logger.info("Experiment directory: %s", experiment_dir)
        logger.info("Per-GPU batch size: %d", per_gpu_batch_size)
        logger.info("Effective global batch size: %d", effective_batch_size)

    fixed_prior_mask = parse_fixed_prior_mask(args.fixed_prior_mask)
    if fixed_prior_mask is not None:
        if not args.use_structure_prior:
            raise ValueError(
                "--fixed-prior-mask requires --use-structure-prior."
            )
        if args.prior_dropout_prob > 0:
            if is_main_process():
                logger.info(
                    "fixed_prior_mask set; forcing prior_dropout_prob=0."
                )
            args.prior_dropout_prob = 0.0
        dataset_prior_mask = fixed_prior_mask
        dataset_prior_dropout = 0.0
    else:
        dataset_prior_mask = [True, True, True]
        dataset_prior_dropout = (
            args.prior_dropout_prob if args.use_structure_prior else 0.0
        )

    if is_main_process():
        logger.info(
            "Structure prior=%s, dataset_prior_mask=%s, prior_dropout=%.3f",
            args.use_structure_prior,
            dataset_prior_mask,
            dataset_prior_dropout,
        )

    resume_state = None
    resumed = False
    if args.resume:
        resume_state, resumed = load_resume_state(
            args.resume, device, force_fresh=args.force_fresh
        )
        if resumed:
            ckpt_args = resume_state["args"]
            for key in [
                "data_path", "missing_modality", "target_modality",
                "source_modalities", "train_split", "valid_split",
                "use_structure_prior", "use_fmd", "use_recur_boundary",
                "use_availability_prompt",
            ]:
                if (hasattr(ckpt_args, key)
                        and getattr(ckpt_args, key) != getattr(args, key)):
                    raise ValueError(
                        f"Resume mismatch for {key}: "
                        f"{getattr(ckpt_args, key)} vs {getattr(args, key)}"
                    )

    source_mods = parse_modalities(args.source_modalities)
    target_mod = args.target_modality.strip().lower()
    if target_mod not in MODALITY_ORDER:
        raise ValueError(f"Unsupported target modality: {target_mod}")
    if target_mod in source_mods:
        raise ValueError("target modality cannot be in source modalities")

    # 打印 availability 向量，便于确认条件
    probe_avail = build_availability_vector(target_mod, 1, torch.device("cpu"))
    if is_main_process():
        logger.info(
            "Availability vector [T1,T1CE,T2,FLAIR] = %s",
            probe_avail.squeeze(0).tolist(),
        )

    train_dataset = make_dataset(
        root=args.data_path,
        split=args.train_split,
        args=args,
        source_mods=source_mods,
        target_mod=target_mod,
        dataset_prior_mask=dataset_prior_mask,
        dataset_prior_dropout=dataset_prior_dropout,
        modality_dropout_prob=args.modality_dropout_prob,
        augment=True,
    )
    val_loader = make_val_loader(
        root=args.data_path,
        split=args.valid_split,
        args=args,
        source_mods=source_mods,
        target_mod=target_mod,
        dataset_prior_mask=dataset_prior_mask,
        dataset_prior_dropout=0.0,
        modality_dropout_prob=0.0,
        batch_size=per_gpu_batch_size,
        num_workers=min(args.num_workers, 8),
        is_distributed=is_distributed,
        world_size=world_size,
        rank=rank,
    )

    if is_distributed:
        train_sampler = DistributedSampler(
            train_dataset, shuffle=True, seed=args.global_seed
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=per_gpu_batch_size,
            shuffle=False,
            sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=args.num_workers > 0,
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        )
    else:
        train_sampler = None
        train_loader = DataLoader(
            train_dataset,
            batch_size=per_gpu_batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=args.num_workers > 0,
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        )

    cond_channels = 4 + (3 if args.use_structure_prior else 0)
    target_channels = 1
    model = DiT_models[args.model](
        input_size=args.input_size,
        patch_size=args.patch_size,
        in_channels=cond_channels,
        cond_channels=cond_channels,
        target_channels=target_channels,
        out_channels=target_channels,
        hidden_size=args.hidden_size,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        learn_sigma=args.learn_sigma,
        use_gradient_checkpointing=args.gradient_checkpointing,
        use_fmd=args.use_fmd,
        use_recur_boundary=args.use_recur_boundary,
        use_availability_prompt=args.use_availability_prompt,
    ).to(device)

    ema = deepcopy(model).to(device)
    requires_grad(ema, False)

    if args.compile:
        try:
            model = torch.compile(model)
            if is_main_process():
                logger.info("torch.compile enabled")
        except Exception as e:
            if is_main_process():
                logger.info(
                    "torch.compile failed, falling back to eager: %s", e
                )

    if is_distributed:
        model = DDP(
            model, device_ids=[device.index], output_device=device.index
        )

    diffusion = create_diffusion(
        timestep_respacing="", learn_sigma=args.learn_sigma
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scaler = GradScaler(enabled=use_scaler)

    steps_per_epoch = len(train_loader) // max(1, args.grad_accum_steps)
    total_steps = max(1, args.epochs * steps_per_epoch)
    lr_lambda = build_lr_lambda(
        args.warmup_steps, total_steps, args.min_lr_ratio
    )

    start_epoch = 0
    train_steps = 0
    best_val = float("inf")
    skipped_steps = 0

    if resumed:
        load_model_state_dict(model, resume_state["model"])
        ema.load_state_dict(resume_state["ema"])
        opt.load_state_dict(resume_state["opt"])
        if "scaler" in resume_state and resume_state["scaler"] is not None:
            try:
                scaler.load_state_dict(resume_state["scaler"])
            except Exception as e:
                print(f"[Resume] scaler load skipped: {e}")
        start_epoch = int(resume_state.get("epoch", 0))
        train_steps = int(resume_state.get("train_steps", 0))
        best_val = float(
            resume_state.get("best_val", float("inf"))
        )
        if args.reset_lr_on_resume:
            train_steps = 0
            print("[Resume] train_steps reset to 0 for LR scheduling")
        print(
            f"[Resume] start_epoch={start_epoch}, "
            f"train_steps={train_steps}"
        )
    else:
        update_ema(ema, unwrap_model(model), decay=0.0)

    unwrap_model(model).train()
    ema.eval()

    if is_main_process():
        logger.info(
            "Training split: %s (total %d samples)",
            args.train_split,
            len(train_dataset),
        )
        if val_loader is not None:
            logger.info(
                "Validation split: %s (%d samples)",
                args.valid_split,
                len(val_loader.dataset),
            )
        logger.info(
            "DiT parameters: %d",
            sum(p.numel() for p in unwrap_model(model).parameters()),
        )
        logger.info(
            "cond_channels=%d, target_channels=%d",
            cond_channels,
            target_channels,
        )
        logger.info("learn_sigma=%s", args.learn_sigma)
        logger.info(
            "Gradient checkpointing=%s", args.gradient_checkpointing
        )
        logger.info("AMP=%s, dtype=%s", use_amp, args.amp_dtype)
        logger.info("torch.compile=%s", args.compile)
        logger.info(
            "Modality dropout=%.3f", args.modality_dropout_prob
        )
        logger.info(
            "Availability prompt=%s", args.use_availability_prompt
        )
        logger.info("FMD enabled=%s", args.use_fmd)
        logger.info(
            "Recur Boundary Attention enabled=%s",
            args.use_recur_boundary,
        )
        logger.info(
            "Structure prior=%s, dataset_prior_mask=%s, "
            "prior_dropout=%.3f",
            args.use_structure_prior,
            dataset_prior_mask,
            dataset_prior_dropout,
        )
        logger.info(
            "LR=%.2e, warmup_steps=%d, total_steps=%d, grad_clip=%.2f",
            args.lr,
            args.warmup_steps,
            total_steps,
            args.grad_clip,
        )

    log_steps = 0
    running_loss = 0.0
    start_time = time()
    opt.zero_grad(set_to_none=True)

    for epoch in range(start_epoch, args.epochs):
        if is_distributed:
            train_sampler.set_epoch(epoch)
        if is_main_process():
            logger.info("Beginning epoch %d", epoch)

        for batch_idx, batch in enumerate(train_loader):
            # ------------------------------------------------------------
            # 关键修正：dataset 返回 2 元组 (cond_img, target_img)
            # availability 由 target_mod 推断，不依赖 dataset
            # ------------------------------------------------------------
            cond_img, target_img = batch[0], batch[1]
            cond_img = cond_img.to(device, non_blocking=True)
            target_img = target_img.to(device, non_blocking=True)

            avail = (
                build_availability_vector(
                    target_mod, target_img.shape[0], device
                )
                if args.use_availability_prompt else None
            )

            cond_img = ensure_seven_channel_cond(
                cond_img, source_mods, target_mod,
                args.use_structure_prior
            )

            t = torch.randint(
                0, diffusion.num_timesteps,
                (target_img.shape[0],), device=device
            )
            noise = torch.randn_like(target_img)

            if args.use_availability_prompt:
                conditioned_model = lambda x, timesteps: model(
                    cond_img, x, timesteps, availability=avail
                )
            else:
                conditioned_model = lambda x, timesteps: model(
                    cond_img, x, timesteps
                )

            with autocast(
                enabled=use_amp,
                dtype=amp_dtype if use_amp else torch.float32
            ):
                loss_dict = diffusion.training_losses(
                    conditioned_model, target_img, t, noise=noise
                )
                loss = loss_dict["loss"].mean()

            loss_ok = torch.isfinite(loss).all()
            if is_distributed:
                ok_tensor = loss_ok.to(torch.int32)
                dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN)
                loss_ok = bool(ok_tensor.item())

            if not loss_ok:
                skipped_steps += 1
                if is_main_process() and skipped_steps % 10 == 1:
                    logger.info(
                        "[Skip] non-finite loss at epoch=%d batch=%d "
                        "(total skipped=%d)",
                        epoch, batch_idx, skipped_steps,
                    )
                opt.zero_grad(set_to_none=True)
                train_steps += 1
                cur_scale = lr_lambda(train_steps)
                set_optimizer_lr(opt, args.lr, cur_scale)
                continue

            scaled_loss = loss / args.grad_accum_steps
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            running_loss += loss.item()
            log_steps += 1

            is_update_step = (
                ((batch_idx + 1) % args.grad_accum_steps == 0)
                or ((batch_idx + 1) == len(train_loader))
            )
            if not is_update_step:
                continue

            if scaler.is_enabled():
                scaler.unscale_(opt)

            grad_finite = all(
                torch.isfinite(p.grad).all()
                for p in model.parameters()
                if p.grad is not None
            )
            if is_distributed:
                ok_tensor = torch.tensor(
                    int(grad_finite), device=device, dtype=torch.int32
                )
                dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN)
                grad_finite = bool(ok_tensor.item())

            if not grad_finite:
                skipped_steps += 1
                if is_main_process() and skipped_steps % 10 == 1:
                    scale_val = (
                        scaler.get_scale() if scaler.is_enabled() else 1.0
                    )
                    logger.info(
                        "[Skip] non-finite grad at epoch=%d batch=%d "
                        "(total skipped=%d, scale=%.0f)",
                        epoch, batch_idx, skipped_steps, scale_val,
                    )
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                opt.zero_grad(set_to_none=True)
                train_steps += 1
                cur_scale = lr_lambda(train_steps)
                set_optimizer_lr(opt, args.lr, cur_scale)
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.grad_clip,
                error_if_nonfinite=False,
            )
            grad_norm_val = (
                float(grad_norm.detach().cpu())
                if torch.is_tensor(grad_norm)
                else float(grad_norm)
            )

            grad_ok = np.isfinite(grad_norm_val)
            if is_distributed:
                ok_tensor = torch.tensor(
                    int(grad_ok), device=device, dtype=torch.int32
                )
                dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN)
                grad_ok = bool(ok_tensor.item())

            if not grad_ok:
                skipped_steps += 1
                if is_main_process() and skipped_steps % 10 == 1:
                    scale_val = (
                        scaler.get_scale() if scaler.is_enabled() else 1.0
                    )
                    logger.info(
                        "[Skip] non-finite grad_norm at epoch=%d batch=%d "
                        "(gnorm=%s, total skipped=%d, scale=%.0f)",
                        epoch, batch_idx, str(grad_norm_val),
                        skipped_steps, scale_val,
                    )
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                opt.zero_grad(set_to_none=True)
                train_steps += 1
                cur_scale = lr_lambda(train_steps)
                set_optimizer_lr(opt, args.lr, cur_scale)
                continue

            if scaler.is_enabled():
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()

            opt.zero_grad(set_to_none=True)

            with torch.no_grad():
                params_ok = all(
                    torch.isfinite(p).all()
                    for p in unwrap_model(model).parameters()
                )
                if is_distributed:
                    ok_tensor = torch.tensor(
                        int(params_ok), device=device,
                        dtype=torch.int32
                    )
                    dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN)
                    params_ok = bool(ok_tensor.item())

                if params_ok:
                    update_ema(
                        ema, unwrap_model(model),
                        decay=args.ema_decay
                    )
                elif is_main_process():
                    logger.info(
                        "[Skip EMA] non-finite params at epoch=%d batch=%d",
                        epoch, batch_idx,
                    )

            train_steps += 1
            cur_scale = lr_lambda(train_steps)
            cur_lr = set_optimizer_lr(opt, args.lr, cur_scale)

            if train_steps % args.log_every == 0:
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                elapsed = max(time() - start_time, 1e-6)
                steps_per_sec = log_steps / elapsed
                avg_loss = torch.tensor(
                    running_loss / max(log_steps, 1), device=device
                )
                if is_distributed:
                    dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                    avg_loss = avg_loss / world_size
                if is_main_process():
                    logger.info(
                        "(step=%07d) train_loss=%.6f steps_per_sec=%.2f "
                        "lr=%.2e gnorm=%.3f skipped=%d",
                        train_steps,
                        avg_loss.item(),
                        steps_per_sec,
                        cur_lr,
                        grad_norm_val,
                        skipped_steps,
                    )
                running_loss = 0.0
                log_steps = 0
                start_time = time()

            if args.ckpt_every > 0 and train_steps % args.ckpt_every == 0:
                if is_main_process():
                    ckpt_path = os.path.join(
                        checkpoint_dir, f"{train_steps:07d}.pt"
                    )
                    save_checkpoint(
                        ckpt_path, model, ema, opt, scaler,
                        args, epoch, train_steps, best_val,
                        is_distributed,
                    )
                    logger.info("Saved checkpoint to %s", ckpt_path)

        if val_loader is not None:
            val_loss = evaluate_validation(
                model, ema, diffusion, val_loader, device,
                args, use_amp, amp_dtype, source_mods, target_mod,
            )
            if is_main_process():
                logger.info(
                    "(epoch=%d) val_loss=%.6f", epoch, val_loss
                )
            if val_loss < best_val:
                best_val = val_loss
                if is_main_process():
                    best_path = os.path.join(checkpoint_dir, "best.pt")
                    save_checkpoint(
                        best_path, model, ema, opt, scaler,
                        args, epoch, train_steps, best_val,
                        is_distributed,
                    )
                    logger.info(
                        "Saved new best checkpoint to %s", best_path
                    )

    cleanup()


def make_val_loader(root, split, args, source_mods, target_mod,
                    dataset_prior_mask, dataset_prior_dropout,
                    modality_dropout_prob, batch_size, num_workers,
                    is_distributed, world_size, rank):
    try:
        dataset = make_dataset(
            root=root,
            split=split,
            args=args,
            source_mods=source_mods,
            target_mod=target_mod,
            dataset_prior_mask=dataset_prior_mask,
            dataset_prior_dropout=dataset_prior_dropout,
            modality_dropout_prob=modality_dropout_prob,
            augment=False,
        )
    except (ValueError, FileNotFoundError):
        return None

    sampler = None
    if is_distributed:
        sampler = DistributedSampler(
            dataset, shuffle=False, seed=args.global_seed
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=num_workers > 0,
    )


@torch.no_grad()
def evaluate_validation(model, ema, diffusion, val_loader, device,
                        args, use_amp, amp_dtype,
                        source_mods, target_mod):
    ema.eval()
    unwrap_model(ema).eval()
    total_loss = 0.0
    n_batches = 0

    for batch in val_loader:
        # 关键修正：dataset 返回 2 元组
        cond_img, target_img = batch[0], batch[1]
        cond_img = cond_img.to(device, non_blocking=True)
        target_img = target_img.to(device, non_blocking=True)
        avail = (
            build_availability_vector(
                target_mod, target_img.shape[0], device
            )
            if args.use_availability_prompt else None
        )

        cond_img = ensure_seven_channel_cond(
            cond_img, source_mods, target_mod,
            args.use_structure_prior
        )
        t = torch.randint(
            0, diffusion.num_timesteps,
            (target_img.shape[0],), device=device
        )
        noise = torch.randn_like(target_img)

        if args.use_availability_prompt:
            conditioned_model = lambda x, timesteps: unwrap_model(ema)(
                cond_img, x, timesteps, availability=avail
            )
        else:
            conditioned_model = lambda x, timesteps: unwrap_model(ema)(
                cond_img, x, timesteps
            )

        with autocast(
            enabled=use_amp,
            dtype=amp_dtype if use_amp else torch.float32
        ):
            loss_dict = diffusion.training_losses(
                conditioned_model, target_img, t, noise=noise
            )
            loss = loss_dict["loss"].mean()

        if torch.isfinite(loss).all():
            total_loss += loss.item()
            n_batches += 1

    ema.train()
    unwrap_model(ema).train()
    return total_loss / max(n_batches, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--missing-modality", type=str, required=True)
    parser.add_argument("--target-modality", type=str, required=True)
    parser.add_argument("--source-modalities", type=str, required=True)
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument("--valid-split", type=str, default="valid")
    parser.add_argument("--results-dir", type=str, default="./results")
    parser.add_argument("--model", type=str, default="DiT-S-8")
    parser.add_argument("--input-size", type=int, default=256)
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=384)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--mlp-ratio", type=float, default=4.0)
    parser.add_argument("--learn-sigma", action="store_true")
    parser.add_argument("--use-structure-prior", action="store_true")
    parser.add_argument("--use-fmd", action="store_true")
    parser.add_argument("--use-recur-boundary", action="store_true")
    parser.add_argument("--use-availability-prompt", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--global-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=0.5)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--amp-dtype", type=str, default="bf16",
                        choices=["off", "fp16", "bf16"])
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=5000)
    parser.add_argument("--val-every", type=int, default=5000)
    parser.add_argument("--save-best", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--force-fresh", action="store_true")
    parser.add_argument("--reset-lr-on-resume", action="store_true")
    parser.add_argument("--global-seed", type=int, default=42)
    parser.add_argument("--modality-dropout-prob", type=float, default=0.0)
    parser.add_argument("--prior-dropout-prob", type=float, default=0.0)
    parser.add_argument("--fixed-prior-mask", type=str, default=None)
    parser.add_argument("--use-recur-boundary-layers", type=int, default=3)
    parser.add_argument("--use-recur-boundary-internal-dim", type=int,
                        default=128)
    parser.add_argument("--use-recur-boundary-window-size", type=int,
                        default=7)
    args = parser.parse_args()

    main(args)