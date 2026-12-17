import torch
import torch.nn as nn
import torch.nn.functional as F


def norm3d(num_channels, num_groups=8):
    """
    优先用 GroupNorm；当通道数无法被 num_groups 整除时，自动回退到 InstanceNorm。
    GroupNorm 不依赖 batch 统计量，batch_size=1 也能稳定训练。
    """
    if num_channels % num_groups == 0:
        return nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)
    # 回退：找不超过 8 的最大公约数分组
    for g in range(min(8, num_channels), 1, -1):
        if num_channels % g == 0:
            return nn.GroupNorm(num_groups=g, num_channels=num_channels)
    return nn.InstanceNorm3d(num_channels, affine=True)


class DoubleConv3D(nn.Module):
    def __init__(self, in_ch, out_ch, mid_ch=None):
        super().__init__()
        if mid_ch is None:
            mid_ch = out_ch
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            norm3d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False),
            norm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class Down3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.mp = nn.Sequential(
            nn.MaxPool3d(2),
            DoubleConv3D(in_ch, out_ch),
        )

    def forward(self, x):
        return self.mp(x)


class Up3D(nn.Module):
    def __init__(self, in_ch, out_ch, trilinear=True):
        super().__init__()
        if trilinear:
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True),
                nn.Conv3d(in_ch, out_ch, kernel_size=1),
            )
        else:
            self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv3D(2 * out_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffZ = x2.size()[2] - x1.size()[2]
        diffY = x2.size()[3] - x1.size()[3]
        diffX = x2.size()[4] - x1.size()[4]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2,
                        diffZ // 2, diffZ - diffZ // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class LightUNet3D(nn.Module):
    """
    输入:  (B, 4, D, H, W)
    输出:  (B, 4, D, H, W) logits
    归一化: 全部使用 GroupNorm，适配 batch_size=1 训练。
    """
    def __init__(self, in_channels=4, num_classes=4, trilinear=False):
        super().__init__()
        factor = 2 if trilinear else 1

        self.inc = DoubleConv3D(in_channels, 64)
        self.down1 = Down3D(64, 128)
        self.down2 = Down3D(128, 256)
        self.down3 = Down3D(256, 512)
        self.down4 = Down3D(512, 1024 // factor)

        self.up1 = Up3D(1024 // factor, 512 // factor, trilinear)
        self.up2 = Up3D(512 // factor, 256 // factor, trilinear)
        self.up3 = Up3D(256 // factor, 128 // factor, trilinear)
        self.up4 = Up3D(128 // factor, 64, trilinear)

        self.outc = OutConv3D(64, num_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits