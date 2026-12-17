#!/usr/bin/env python3
"""
3D U-Net 训练脚本（GroupNorm + Modality Dropout 版本）

用法：
  从头训练：
    python train_3d.py \
        --data /opt/data/private/DATA/BraTS/BraTS2023/train \
        --output ./models/3d_segmenter_v2 \
        --target-shape 128 128 128 \
        --batch-size 1 --num-workers 8 --epochs 200 \
        --modality-dropout-prob 0.3 --amp

  从已有权重继续训练：
    python train_3d.py ... --resume ./models/3d_segmenter/best_3d_segmenter.pth
"""
import os
import csv
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.segnet_3d import LightUNet3D
from utils.brats_utils import BraTS3DDataset, split_cases
from utils.metrics import dice_coefficient


def dice_loss(pred, target, smooth=1.0):
    pred = torch.softmax(pred, dim=1)
    target_onehot = torch.zeros_like(pred)
    target_onehot.scatter_(1, target.unsqueeze(1), 1)
    intersection = (pred * target_onehot).sum(dim=(2, 3, 4))
    union = pred.sum(dim=(2, 3, 4)) + target_onehot.sum(dim=(2, 3, 4))
    dice = (2. * intersection + smooth) / (union + smooth)
    return 1 - dice.mean()


def load_pretrained_weights(model, resume_path, device):
    """兼容 3 种保存格式：完整模块 / state_dict / checkpoint dict"""
    print(f"[Resume] Loading weights from: {resume_path}")
    obj = torch.load(resume_path, map_location=device, weights_only=False)

    if isinstance(obj, nn.Module):
        state_dict = obj.state_dict()
        print("[Resume] Detected full nn.Module object.")
    elif isinstance(obj, dict) and 'model_state_dict' in obj:
        state_dict = obj['model_state_dict']
        print("[Resume] Detected checkpoint dict with 'model_state_dict'.")
    elif isinstance(obj, dict):
        state_dict = obj
        print("[Resume] Detected raw state_dict.")
    else:
        raise TypeError(f"Unsupported checkpoint format: {type(obj)}")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[Resume][Warning] Missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"[Resume][Warning] Unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")
    print("[Resume] Weights loaded.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--target-shape', type=int, nargs=3, default=[128, 128, 128])
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--val-split', type=float, default=0.2)
    parser.add_argument('--test-split', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--modality-dropout-prob', type=float, default=0.3,
                        help='每个训练样本以该概率随机将某个模态通道置零')
    args = parser.parse_args()

    # ------------------ 基础设置 ------------------
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    os.makedirs(args.output, exist_ok=True)
    device = torch.device(args.device)
    print(f"Using device: {device}")
    print(f"AMP: {args.amp}  |  modality_dropout_prob: {args.modality_dropout_prob}")

    # ------------------ 日志文件 ------------------
    log_path = os.path.join(args.output, 'train_log.csv')
    log_f = open(log_path, 'w', newline='', encoding='utf-8')
    log_w = csv.writer(log_f)
    log_w.writerow(['epoch', 'lr', 'train_loss', 'val_loss',
                    'mean_dice', 'dice_wt', 'dice_tc', 'dice_et'])
    log_f.flush()
    print(f"训练日志将写入: {log_path}")

    # ------------------ 数据划分 ------------------
    train_cases, val_cases, test_cases = split_cases(
        args.data,
        val_split=args.val_split,
        test_split=args.test_split,
        seed=args.seed,
    )
    print(f"Train: {len(train_cases)} | Val: {len(val_cases)} | Test: {len(test_cases)}")

    train_dataset = BraTS3DDataset(
        args.data, train_cases,
        target_shape=tuple(args.target_shape),
        transform=True,
        modality_dropout_prob=args.modality_dropout_prob,
    )
    val_dataset = BraTS3DDataset(
        args.data, val_cases,
        target_shape=tuple(args.target_shape),
        transform=False,
        modality_dropout_prob=0.0,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(2 if args.num_workers > 0 else None),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(2 if args.num_workers > 0 else None),
    )

    # ------------------ 模型与优化器 ------------------
    model = LightUNet3D(in_channels=4, num_classes=4, trilinear=False).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    ce_loss = nn.CrossEntropyLoss()

    if args.resume:
        load_pretrained_weights(model, args.resume, device)

    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    best_val_dice = 0.0
    patience_counter = 0
    best_path = os.path.join(args.output, 'best_3d_segmenter.pth')

    # ------------------ 训练循环 ------------------
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{args.epochs} [Train]')
        for imgs, labels in pbar:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if args.amp:
                with torch.cuda.amp.autocast():
                    logits = model(imgs)
                    loss = ce_loss(logits, labels) + dice_loss(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(imgs)
                loss = ce_loss(logits, labels) + dice_loss(logits, labels)
                loss.backward()
                optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss /= len(train_dataset)
        scheduler.step()

        # ---------- 验证：区域 Dice（WT / TC / ET）----------
        model.eval()
        val_loss = 0.0
        dice_wt_list, dice_tc_list, dice_et_list = [], [], []

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                if args.amp:
                    with torch.cuda.amp.autocast():
                        logits = model(imgs)
                        loss = ce_loss(logits, labels) + dice_loss(logits, labels)
                else:
                    logits = model(imgs)
                    loss = ce_loss(logits, labels) + dice_loss(logits, labels)

                val_loss += loss.item() * imgs.size(0)
                pred = logits.argmax(dim=1).cpu().numpy()
                gt = labels.cpu().numpy()

                for b in range(pred.shape[0]):
                    p = pred[b]
                    g = gt[b]

                    wt_p = np.isin(p, [1, 2, 3])
                    wt_g = np.isin(g, [1, 2, 3])
                    tc_p = np.isin(p, [1, 3])
                    tc_g = np.isin(g, [1, 3])
                    et_p = (p == 3)
                    et_g = (g == 3)

                    dice_wt_list.append(dice_coefficient(wt_p, wt_g))
                    dice_tc_list.append(dice_coefficient(tc_p, tc_g))
                    dice_et_list.append(dice_coefficient(et_p, et_g))

        val_loss /= len(val_dataset)
        mean_dice_wt = float(np.mean(dice_wt_list)) if dice_wt_list else 0.0
        mean_dice_tc = float(np.mean(dice_tc_list)) if dice_tc_list else 0.0
        mean_dice_et = float(np.mean(dice_et_list)) if dice_et_list else 0.0
        mean_dice = (mean_dice_wt + mean_dice_tc + mean_dice_et) / 3.0

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:03d} | LR: {current_lr:.2e} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Mean Dice: {mean_dice:.4f} | "
              f"WT: {mean_dice_wt:.4f} TC: {mean_dice_tc:.4f} ET: {mean_dice_et:.4f}")

        # 写日志
        log_w.writerow([epoch, current_lr, train_loss, val_loss,
                        mean_dice, mean_dice_wt, mean_dice_tc, mean_dice_et])
        log_f.flush()

        # ---------- 保存最佳模型 ----------
        if mean_dice > best_val_dice:
            best_val_dice = mean_dice
            patience_counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'best_val_dice': best_val_dice,
                'args': vars(args),
            }, best_path)
            torch.save(model.state_dict(),
                       os.path.join(args.output, 'best_3d_segmenter_state_dict.pth'))
            print(f"  -> Best model saved (Mean Dice = {mean_dice:.4f}, epoch = {epoch})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping after {args.patience} epochs without improvement.")
                break

    log_f.close()
    print(f"Training finished. Best validation mean Dice: {best_val_dice:.4f}")
    final_path = os.path.join(args.output, 'final_3d_segmenter.pth')
    torch.save(model, final_path)
    print(f"Final model saved to {final_path}")


if __name__ == '__main__':
    main()