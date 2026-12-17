import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict

__all__ = ["LightUNet"]


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, mid_ch=None):
        super().__init__()
        if mid_ch is None:
            mid_ch = out_ch
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.mp = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch)
        )

    def forward(self, x):
        return self.mp(x)


class Up(nn.Module):
    """
    上采样 + 跳跃连接
    in_channels:  低分辨率特征图 x1 的通道数
    out_channels: 跳跃连接特征图 x2 的通道数，同时也是输出通道数
    """
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
                nn.Conv2d(in_channels, out_channels, kernel_size=1)
            )
        else:
            # 转置卷积：直接将通道数从 in_channels 降到 out_channels，同时分辨率翻倍
            self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        # 拼接 x2 (out_channels) + x1 (out_channels) = 2*out_channels
        self.conv = DoubleConv(2 * out_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 对齐尺寸（应对输入为奇数分辨率的情况）
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        return self.conv(x)


class LightUNet(nn.Module):
    """4 通道输入（t1, t1ce, t2, flair），4 类输出（背景, 坏死核心, 水肿, 增强肿瘤）"""
    def __init__(self, in_channels=4, num_classes=4, bilinear=False):
        super().__init__()
        self.n_channels = in_channels
        self.n_classes = num_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        # in_channels: 上一层的输出, out_channels: 跳跃连接的通道数
        self.up1 = Up(1024 // factor, 512 // factor, bilinear)
        self.up2 = Up(512 // factor, 256 // factor, bilinear)
        self.up3 = Up(256 // factor, 128 // factor, bilinear)
        self.up4 = Up(128 // factor, 64, bilinear)

        self.outc = OutConv(64, num_classes)

    def forward(self, x):
        x1 = self.inc(x)        # 64
        x2 = self.down1(x1)     # 128
        x3 = self.down2(x2)     # 256
        x4 = self.down3(x3)     # 512
        x5 = self.down4(x4)     # 1024 or 512

        x = self.up1(x5, x4)    # 1024->512, concat 512 -> 512
        x = self.up2(x, x3)     # 512->256, concat 256 -> 256
        x = self.up3(x, x2)     # 256->128, concat 128 -> 128
        x = self.up4(x, x1)     # 128->64, concat 64 -> 64
        logits = self.outc(x)
        return logits

    def predict(self, modalities: Dict[str, np.ndarray]) -> np.ndarray:
        """与 BraTSSegmenter.predict 接口一致"""
        order = ['t1', 't1ce', 't2', 'flair']
        imgs = []
        for mod in order:
            arr = modalities[mod]
            if arr.ndim == 2:
                arr = arr[np.newaxis, ...]
            imgs.append(arr)
        img = np.concatenate(imgs, axis=0)  # (4, H, W)
        img = torch.from_numpy(img).float().unsqueeze(0)  # (1, 4, H, W)
        device = next(self.parameters()).device
        img = img.to(device)
        self.eval()
        with torch.no_grad():
            logits = self.forward(img)
            pred = logits.argmax(dim=1).cpu().numpy().squeeze(0)
        return pred.astype(np.uint8)