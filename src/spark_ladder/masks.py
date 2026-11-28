# -*- coding: utf-8 -*-
"""行相关（row-dependent）因果注意力掩码。

同一批里中文行和英文行的可见窗口不同：中文行走"分段宽窗"
（stride 抽样跨全窗口，保留长程位置），英文行走稠密中等窗口。
这让"语言"成为一个结构先验，而不是靠数据自己学出来。
"""
import numpy as np
import torch


def _to_t(a, dtype=torch.int64):
    a = np.ascontiguousarray(a)
    return torch.frombuffer(bytearray(a.tobytes()), dtype=dtype).reshape(a.shape)


def build_masks(is_zh, T, dense_w=512, wide_w=4096, stride=8, device="cpu"):
    """返回 (dense, wide)，形状 [1,1,T,T]，两组头共享。

    dense: 距离 < dense_w 的因果窗口
    wide : 中文行 -> 因果 + (距离 < wide_w 且距离 % stride == 0) + 近端稠密
           英文行 -> 因果 + 距离 < dense_w*2
    """
    i = torch.arange(T, device=device).unsqueeze(1)
    j = torch.arange(T, device=device).unsqueeze(0)
    causal = j <= i
    dist = i - j
    dense = causal & (dist < dense_w)
    wide = causal & (dist < wide_w) & (((dist % stride) == 0) | (dist < stride))
    mid = causal & (dist < dense_w * 2)
    if isinstance(is_zh, torch.Tensor):
        zh = is_zh.to(device).bool()
        if zh.dim() == 1:
            zh = zh.unsqueeze(0)
    else:
        zh_np = np.asarray(is_zh, dtype=bool)
        if zh_np.ndim == 1:
            zh_np = zh_np[None, :]      # (T,) -> (1, T)
        zh = _to_t(zh_np, torch.bool).to(device)   # (B, T)
    zh = zh.unsqueeze(-1)               # (B, T, 1)
    wide_m = torch.where(zh, wide.unsqueeze(0), mid.unsqueeze(0))
    return dense.unsqueeze(0).unsqueeze(0), wide_m.unsqueeze(1)
