# models.py
import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from timm.models.vision_transformer import PatchEmbed, Attention, Mlp
except ImportError:

    class PatchEmbed(nn.Module):
        def __init__(self, img_size=256, patch_size=8, in_chans=1,
                     embed_dim=384, bias=True):
            super().__init__()
            self.patch_size = (patch_size, patch_size)
            self.num_patches = (img_size // patch_size) ** 2
            self.proj = nn.Conv2d(in_chans, embed_dim,
                                  kernel_size=patch_size,
                                  stride=patch_size, bias=bias)

        def forward(self, x):
            x = self.proj(x)
            return x.flatten(2).transpose(1, 2)

    class Attention(nn.Module):
        def __init__(self, dim, num_heads=8, qkv_bias=True, **kwargs):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
            self.proj = nn.Linear(dim, dim)

        def forward(self, x):
            B, N, C = x.shape
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads,
                                      self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            attn = attn.softmax(dim=-1)
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
            return self.proj(x)

    class Mlp(nn.Module):
        def __init__(self, in_features, hidden_features,
                     act_layer=nn.GELU, drop=0.0):
            super().__init__()
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.act = act_layer()
            self.fc2 = nn.Linear(hidden_features, in_features)
            self.drop = nn.Dropout(drop)

        def forward(self, x):
            x = self.fc1(x)
            x = self.act(x)
            x = self.drop(x)
            x = self.fc2(x)
            return self.drop(x)


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def sinusoidal_embedding(t, dim=256, max_period=10000):
    """正弦时间/标量嵌入。t: (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=t.device)
        / half
    )
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat(
            [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
        )
    return embedding


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t):
        t_freq = sinusoidal_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)


class AvailabilityEmbedder(nn.Module):
    """4 维二进制可用性向量 -> hidden_size。"""
    def __init__(self, hidden_size=384, avail_dim=4):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(avail_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, avail):
        return self.mlp(avail.float())



class LocalWindowAttention(nn.Module):
    """Local Q-K-V attention over a 7x7 sliding neighborhood."""

    def __init__(self, dim, window_size=7, head_dim=32):
        super().__init__()

        self.dim = dim
        self.window_size = window_size
        self.head_dim = head_dim

        self.qkv_conv = nn.Conv2d(
            dim, head_dim * 3,
            kernel_size=3, padding=1
        )

        self.out_conv = nn.Conv2d(
            head_dim, dim, kernel_size=1
        )

        self.norm = nn.GroupNorm(32, dim)
        self.scale = head_dim ** -0.5

    def forward(self, x):
        B, C, H, W = x.shape
        residual = x

        qkv = self.qkv_conv(x)
        q, k, v = torch.chunk(qkv, 3, dim=1)

        pad = self.window_size // 2
        K = self.window_size ** 2
        N = H * W

        # Query: (B, D, N)
        q = F.unfold(
            q, kernel_size=1
        ).view(B, self.head_dim, N)

        # Key and value: (B, D, K, N)
        k = F.unfold(
            k,
            kernel_size=self.window_size,
            padding=pad
        ).view(B, self.head_dim, K, N)

        v = F.unfold(
            v,
            kernel_size=self.window_size,
            padding=pad
        ).view(B, self.head_dim, K, N)

        # Q-K dot product over feature dimension D
        # Result: (B, K, N)
        attn = torch.einsum(
            'bdn,bdkn->bkn', q, k
        ) * self.scale

        # Normalize over local neighborhood K
        attn = torch.softmax(attn, dim=1)

        # Weighted sum of local values
        # Result: (B, D, N)
        out = torch.einsum(
            'bkn,bdkn->bdn', attn, v
        )

        out = out.reshape(
            B, self.head_dim, H, W
        )

        out = self.out_conv(out)

        return self.norm(out + residual)



class RecurBoundaryAttention(nn.Module):
    """递归边界注意力：投影到 internal_dim，重复 3 次局部窗口注意力。"""
    def __init__(self, dim, num_layers=3, internal_dim=128,
                 window_size=7, head_dim=32):
        super().__init__()
        self.project_in = nn.Conv2d(dim, internal_dim, kernel_size=1)
        self.project_out = nn.Conv2d(internal_dim, dim, kernel_size=1)
        self.layers = nn.ModuleList([
            LocalWindowAttention(internal_dim, window_size=window_size,
                                 head_dim=head_dim)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.GroupNorm(32, dim)

    def forward(self, x):
        residual = x
        x = self.project_in(x)
        for layer in self.layers:
            x = layer(x)
        x = self.project_out(x)
        return self.final_norm(x + residual)


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim,
                 dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_emb_dim, out_channels)
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.skip = (nn.Conv2d(in_channels, out_channels, 1)
                     if in_channels != out_channels else nn.Identity())

    def forward(self, x, time_emb):
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        h = h + self.time_proj(time_emb)[:, :, None, None]
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        return h + self.skip(x)


class FeatureMapDenoiser(nn.Module):
    """FMD：内部时间条件残差卷积 + 通道门控。
    时间条件来自扩散时间步 t，而非内部随机标量。
    """
    def __init__(self, feature_dim, hidden_dim=64,
                 num_res_blocks=2, freq_dim=256):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.freq_dim = freq_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(hidden_dim * 4, hidden_dim * 4),
        )
        self.conv_in = nn.Conv2d(feature_dim, hidden_dim,
                                 kernel_size=3, padding=1)
        self.res_blocks = nn.ModuleList([
            ResBlock(hidden_dim, hidden_dim,
                     time_emb_dim=hidden_dim * 4)
            for _ in range(num_res_blocks)
        ])
        self.conv_out = nn.Sequential(
            nn.GroupNorm(32, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, feature_dim,
                      kernel_size=3, padding=1),
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feature_dim, feature_dim // 4),
            nn.GELU(),
            nn.Linear(feature_dim // 4, feature_dim),
            nn.Sigmoid(),
        )

    def forward(self, x, t):
        """x: (B, feature_dim, H, W)
        t: (B,) 扩散时间步（0~T-1），内部会归一化到 [0,1]
        """
        t = t.view(-1).float()
        # 扩散时间步通常是 0..999，归一化到 [0,1] 后再做正弦嵌入
        if t.max() > 1.0:
            t = t / 1000.0
        t_emb = sinusoidal_embedding(t, self.freq_dim)
        time_emb = self.time_mlp(t_emb)
        h = self.conv_in(x)
        for block in self.res_blocks:
            h = block(h, time_emb)
        out = self.conv_out(h)
        gate_coeff = self.gate(x).unsqueeze(-1).unsqueeze(-1)
        out = out * gate_coeff
        return x + out


class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0,
                 use_fmd=False, fmd_kwargs=None, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size,
                                  elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads,
                              qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size,
                                  elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size,
                       hidden_features=mlp_hidden_dim,
                       act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )
        self.use_fmd = use_fmd
        if use_fmd:
            fmd_kwargs = fmd_kwargs or {}
            self.fmd = FeatureMapDenoiser(feature_dim=hidden_size,
                                          **fmd_kwargs)

    def forward(self, x, c, t):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)
        # attention
        x = x + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa)
        )
        # FMD：位于 attention 之后、第二个 LayerNorm/MLP 之前
        # 时间条件使用扩散时间步 t，而非内部随机标量
        if self.use_fmd:
            B, N, C = x.shape
            H = W = int(N ** 0.5)
            x_feat = x.transpose(1, 2).view(B, C, H, W)
            x_feat = self.fmd(x_feat, t)
            x = x_feat.view(B, C, N).transpose(1, 2)
        # MLP
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size,
                                       elementwise_affine=False,
                                       eps=1e-6)
        self.linear = nn.Linear(
            hidden_size, patch_size * patch_size * out_channels,
            bias=True,
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class DiT(nn.Module):
    """APBR-DiT：双分支 Patch Embedding + 可用性嵌入
    + 递归边界注意力 + FMD（时间条件来自扩散时间步）。
    """
    def __init__(
        self,
        input_size=256,
        patch_size=8,
        in_channels=None,
        cond_channels=7,
        target_channels=1,
        out_channels=1,
        hidden_size=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        learn_sigma=False,
        use_gradient_checkpointing=False,
        use_fmd=False,
        fmd_kwargs=None,
        use_recur_boundary=False,
        recur_boundary_layers=3,
        recur_boundary_internal_dim=128,
        recur_boundary_window_size=7,
        use_availability_prompt=True,
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.cond_channels = cond_channels
        self.target_channels = target_channels
        self.out_channels = out_channels * 2 if learn_sigma else out_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.use_availability_prompt = use_availability_prompt
        self.use_gradient_checkpointing = use_gradient_checkpointing

        # 双分支 Patch Embedding（论文要求：7-channel 与 1-channel 独立嵌入）
        self.cond_embedder = PatchEmbed(
            input_size, patch_size, cond_channels, hidden_size, bias=True
        )
        self.x_embedder = PatchEmbed(
            input_size, patch_size, target_channels, hidden_size, bias=True
        )
        num_patches = self.cond_embedder.num_patches

        # 固定二维 sin-cos 位置编码（论文要求：不可训练）
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches, hidden_size), requires_grad=False
        )
        self.t_embedder = TimestepEmbedder(hidden_size)

        if use_availability_prompt:
            self.avail_embedder = AvailabilityEmbedder(
                hidden_size, avail_dim=4
            )
        else:
            self.avail_embedder = None

        self.use_recur_boundary = use_recur_boundary
        if use_recur_boundary:
            self.recur_boundary = RecurBoundaryAttention(
                dim=hidden_size,
                num_layers=recur_boundary_layers,
                internal_dim=recur_boundary_internal_dim,
                window_size=recur_boundary_window_size,
                head_dim=32,
            )

        self.blocks = nn.ModuleList([
            DiTBlock(
                hidden_size,
                num_heads,
                mlp_ratio=mlp_ratio,
                use_fmd=use_fmd,
                fmd_kwargs=fmd_kwargs,
            )
            for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size,
                                      self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # 固定 sin-cos 位置编码
        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1],
            int(self.cond_embedder.num_patches ** 0.5),
        )
        self.pos_embed.data.copy_(
            torch.from_numpy(pos_embed).float().unsqueeze(0)
        )

        for embedder in [self.cond_embedder, self.x_embedder]:
            w = embedder.proj.weight.data
            nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
            if embedder.proj.bias is not None:
                nn.init.constant_(embedder.proj.bias, 0)

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        if self.avail_embedder is not None:
            nn.init.normal_(self.avail_embedder.mlp[0].weight, std=0.02)
            nn.init.normal_(self.avail_embedder.mlp[2].weight, std=0.02)

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        return x.reshape(shape=(x.shape[0], c, h * p, h * p))

    def forward(self, cond, x_t, t, availability=None):
        """
        cond: (B, 7, H, W) 条件张量
        x_t: (B, 1, H, W) 噪声目标
        t: (B,) 扩散时间步（同时用于 TimestepEmbedder 和 FMD）
        availability: (B, 4) 二进制可用性向量
        """
        c_tok = self.cond_embedder(cond)
        x_tok = self.x_embedder(x_t)
        x = c_tok + x_tok + self.pos_embed

        t_emb = self.t_embedder(t)
        if self.use_availability_prompt:
            assert availability is not None, \
                "availability must be provided when use_availability_prompt=True"
            a_emb = self.avail_embedder(availability.float())
            c = t_emb + a_emb
        else:
            c = t_emb

        if self.use_recur_boundary:
            B, N, C = x.shape
            H = W = int(N ** 0.5)
            x_2d = x.transpose(1, 2).view(B, C, H, W)
            x_2d = self.recur_boundary(x_2d)
            x = x_2d.view(B, C, N).transpose(1, 2)

        # 将扩散时间步 t 传入每个 DiTBlock，供 FMD 使用
        for block in self.blocks:
            if self.use_gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, c, t, use_reentrant=False
                )
            else:
                x = block(x, c, t)

        x = self.final_layer(x, c)
        return self.unpatchify(x)

    def audit(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters()
                        if p.requires_grad)
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "non_trainable_parameters": total - trainable,
            "pos_embed_requires_grad": self.pos_embed.requires_grad,
            "cond_embedder_count": 1,
            "x_embedder_count": 1,
            "availability_embedder": self.avail_embedder is not None,
            "groupnorm_count": sum(
                isinstance(m, nn.GroupNorm) for m in self.modules()
            ),
            "layernorm_count": sum(
                isinstance(m, nn.LayerNorm) for m in self.modules()
            ),
        }


def get_2d_sincos_pos_embed(embed_dim, grid_size,
                            cls_token=False, extra_tokens=0):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0)
    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate(
            [np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0
        )
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0
    emb_h = get_1d_sincos_pos_embed_from_grid(
        embed_dim // 2, grid[0]
    )
    emb_w = get_1d_sincos_pos_embed_from_grid(
        embed_dim // 2, grid[1]
    )
    emb = np.concatenate([emb_h, emb_w], axis=1)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.
    omega = 1. / 10000 ** omega
    pos = pos.reshape(-1)
    out = np.einsum('m,d->md', pos, omega)
    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    emb = np.concatenate([emb_sin, emb_cos], axis=1)
    return emb


DiT_models = {
    'DiT-S-8': DiT,
}