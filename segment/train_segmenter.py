#!/usr/bin/env python3
"""
从按病例文件夹存放的 .npy 切片中训练分割器。
"""
import argparse
import os
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import random

from segnet_model import LightUNet


class NPYSegmentationDataset(Dataset):
    """从文件夹结构中读取切片"""
    def __init__(self, root_dir, transform=None):
        self.root = root_dir
        self.transform = transform
        self.samples = self._build_index()

    def _build_index(self):
        samples = []
        for case_id in sorted(os.listdir(self.root)):
            case_path = os.path.join(self.root, case_id)
            if not os.path.isdir(case_path):
                continue
            # 通过存在 seg 文件来判断有效切片
            seg_files = [f for f in os.listdir(case_path) if f.startswith("seg_slice")]
            for seg_f in seg_files:
                # seg_slice000.npy -> 000
                slice_str = seg_f.replace("seg_slice", "").replace(".npy", "")
                try:
                    slice_idx = int(slice_str)
                except ValueError:
                    continue
                # 检查四个模态是否都存在
                mods_ok = all(
                    os.path.exists(os.path.join(case_path, f"{mod}_slice{slice_idx:03d}.npy"))
                    for mod in ["t1", "t1ce", "t2", "flair"]
                )
                if mods_ok:
                    samples.append((case_id, slice_idx))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        case_id, slice_idx = self.samples[idx]
        case_path = os.path.join(self.root, case_id)
        imgs = []
        for mod in ["t1", "t1ce", "t2", "flair"]:
            arr = np.load(os.path.join(case_path, f"{mod}_slice{slice_idx:03d}.npy"))
            imgs.append(arr.astype(np.float32))
        img = np.stack(imgs, axis=0)  # (4, H, W)

        lbl = np.load(os.path.join(case_path, f"seg_slice{slice_idx:03d}.npy")).astype(np.int64)

        if self.transform:
            if np.random.random() < 0.5:
                img = np.flip(img, axis=-1).copy()
                lbl = np.flip(lbl, axis=-1).copy()

        return torch.from_numpy(img), torch.from_numpy(lbl)


def dice_coefficient_per_class(pred, target, num_classes=4):
    dices = []
    for c in range(num_classes):
        pred_c = (pred == c)
        true_c = (target == c)
        intersection = (pred_c & true_c).sum().float()
        union = pred_c.sum() + true_c.sum()
        if union > 0:
            dice = (2.0 * intersection) / union
        else:
            dice = torch.tensor(float('nan'))
        dices.append(dice)
    return dices


def dice_loss(pred, target, smooth=1.0):
    pred = torch.softmax(pred, dim=1)
    target_onehot = torch.zeros_like(pred)
    target_onehot.scatter_(1, target.unsqueeze(1), 1)
    intersection = (pred * target_onehot).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))
    dice = (2. * intersection + smooth) / (union + smooth)
    return 1 - dice.mean()


def split_dataset(dataset, val_split=0.2, seed=42):
    """按 case_id 划分，避免同一病例的切片分散在训练/验证集"""
    case_ids = sorted(list({case_id for case_id, _ in dataset.samples}))
    random.seed(seed)
    random.shuffle(case_ids)
    val_count = max(1, int(len(case_ids) * val_split))
    val_cases = set(case_ids[:val_count])
    train_indices = []
    val_indices = []
    for i, (case_id, _) in enumerate(dataset.samples):
        if case_id in val_cases:
            val_indices.append(i)
        else:
            train_indices.append(i)
    return train_indices, val_indices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="切片文件夹根目录（包含各病例子文件夹）")
    parser.add_argument("--output", required=True, help="模型保存目录")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (0 for Windows)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    dataset = NPYSegmentationDataset(args.data, transform=True)
    train_idx, val_idx = split_dataset(dataset, val_split=args.val_split, seed=args.seed)

    train_set = torch.utils.data.Subset(dataset, train_idx)
    val_set = torch.utils.data.Subset(dataset, val_idx)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=False)

    device = torch.device(args.device)
    model = LightUNet(in_channels=4, num_classes=4).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    ce_loss = nn.CrossEntropyLoss()

    os.makedirs(args.output, exist_ok=True)
    best_val_dice = 0.0
    best_epoch = 0
    patience_counter = 0
    best_path = os.path.join(args.output, "best_segmenter.pth")

    csv_path = os.path.join(args.output, "training_log.csv")
    csv_fields = ['epoch', 'train_loss', 'val_loss',
                  'dice_necrosis', 'dice_edema', 'dice_enhancing', 'dice_mean']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()

    print(f"训练切片数: {len(train_set)}, 验证切片数: {len(val_set)}")
    for epoch in range(1, args.epochs + 1):
        # 训练
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]")
        for imgs, labels in pbar:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(imgs)
            loss = ce_loss(logits, labels) + dice_loss(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            pbar.set_postfix(loss=loss.item())

        train_loss /= len(train_set)
        scheduler.step()

        # 验证
        # ---------- 验证 ----------
        model.eval()
        val_loss = 0.0
        intersection = torch.zeros(4, device=device, dtype=torch.float64)
        union = torch.zeros(4, device=device, dtype=torch.float64)
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                logits = model(imgs)
                loss = ce_loss(logits, labels) + dice_loss(logits, labels)
                val_loss += loss.item() * imgs.size(0)

                pred = logits.argmax(dim=1)
                for c in range(4):
                    pred_c = (pred == c)
                    true_c = (labels == c)
                    intersection[c] += (pred_c & true_c).sum().float()
                    union[c] += (pred_c.sum() + true_c.sum()).float()

        val_loss /= len(val_set)
        class_dices = []
        for c in range(4):
            if union[c] > 0:
                dice = (2.0 * intersection[c]) / union[c]
            else:
                dice = torch.tensor(float('nan'))
            class_dices.append(dice)
        dice_1 = class_dices[1].item() if not torch.isnan(class_dices[1]) else 0.0
        dice_2 = class_dices[2].item() if not torch.isnan(class_dices[2]) else 0.0
        dice_3 = class_dices[3].item() if not torch.isnan(class_dices[3]) else 0.0
        dice_mean = (dice_1 + dice_2 + dice_3) / 3.0

        print(f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Necrosis: {dice_1:.4f} | Edema: {dice_2:.4f} | Enhancing: {dice_3:.4f} | Mean: {dice_mean:.4f}")

        with open(csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writerow({
                'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
                'dice_necrosis': dice_1, 'dice_edema': dice_2, 'dice_enhancing': dice_3, 'dice_mean': dice_mean
            })

        if dice_mean > best_val_dice:
            best_val_dice = dice_mean
            best_epoch = epoch
            patience_counter = 0
            torch.save(model, best_path)
            print(f"  -> 保存最佳模型 (Mean Dice {dice_mean:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"早停触发：验证 Dice 连续 {args.patience} 轮未提升，停止训练。")
                break

    print(f"训练完成。最佳 epoch: {best_epoch}, 最佳 Mean Dice: {best_val_dice:.4f}")
    final_path = os.path.join(args.output, "final_segmenter.pth")
    torch.save(model, final_path)
    print(f"最终模型保存至 {final_path}")


if __name__ == "__main__":
    from tqdm import tqdm
    main()