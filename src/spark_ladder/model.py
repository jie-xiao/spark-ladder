# -*- coding: utf-8 -*-
"""阶梯先验 Transformer（SparkLM）。

相对普通 Transformer 的四处结构改动：
  1. 嵌入 = 语义阶梯向量（ladder 组合出的质心）平铺到 dim
  2. 层级查表 = addr / zi / sun 三级加性偏置，每个观测 cell 一行
  3. 关系偏置 = addr 编码加到 Q 上（再做 QK^T）
  4. 注意力窗口 = 一半头稠密近端，一半头分段跨远；中文行保留分段宽窗，
     英文行走稠密中等窗（按语言分派的密度窗口）
可选（--gua-dynamics）：快/慢双卦状态机，在输入通道注入 + 注意力 Q 偏置
+ 变化点发射辅助损失。
"""
import numpy as np
import torch
import torch.utils.checkpoint

from .masks import _to_t, build_masks
from .gua import GuaState

nn = torch.nn
F = torch.nn.functional


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        v = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * v * self.g


class LadderAttention(nn.Module):
    """一半头稠密近端、一半头分段跨远；addr 偏置加在 Q 上。"""

    def __init__(self, dim, heads, kv_heads, n_addr):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.dh = dim // heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, kv_heads * self.dh, bias=False)
        self.v = nn.Linear(dim, kv_heads * self.dh, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.rel = nn.Embedding(n_addr, self.dh)

    def _attend(self, q, k, v, mask):
        w = torch.einsum("bhqd,bhkd->bhqk", q, k) * (self.dh ** -0.5)
        w = w.masked_fill(~mask, float("-inf"))
        w = F.softmax(w, dim=-1)
        return torch.einsum("bhqk,bhkd->bhqd", w, v)

    def forward(self, x, dense, wide, addr, qst=None):
        b, T, D = x.shape
        rep = self.heads // self.kv_heads
        q = self.q(x).view(b, T, self.heads, self.dh).transpose(1, 2)
        k = self.k(x).view(b, T, self.kv_heads, self.dh).transpose(1, 2).repeat_interleave(rep, dim=1)
        v = self.v(x).view(b, T, self.kv_heads, self.dh).transpose(1, 2).repeat_interleave(rep, dim=1)
        q = q + self.rel(addr).unsqueeze(1)
        if qst is not None:
            q = q + qst.unsqueeze(1)
        h1 = self.heads // 2
        a = self._attend(q[:, :h1], k[:, :h1], v[:, :h1], dense)
        w = self._attend(q[:, h1:], k[:, h1:], v[:, h1:], wide)
        y = torch.cat([a, w], dim=1).transpose(1, 2).reshape(b, T, D)
        return self.o(y)


class Block(nn.Module):
    def __init__(self, dim, heads, kv_heads, n_addr):
        super().__init__()
        self.n1 = RMSNorm(dim)
        self.attn = LadderAttention(dim, heads, kv_heads, n_addr)
        self.n2 = RMSNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4, bias=False), nn.GELU(), nn.Linear(dim * 4, dim, bias=False))

    def forward(self, x, dense, wide, addr, qst=None):
        x = x + self.attn(self.n1(x), dense, wide, addr, qst)
        return x + self.ff(self.n2(x))


class SparkLM(nn.Module):
    def __init__(self, vocab, dim=2048, layers=16, heads=16, kv_heads=4,
                 cells=(48, 2204, 7175), init_vec=None, use_ladder=True,
                 gua_dyn=False, log_prior=None, gua_cell_map=None, w_fast0=0.1):
        super().__init__()
        self.dim = dim
        self.use_ladder = use_ladder
        self.gua_dyn = gua_dyn
        self.tok = nn.Embedding(vocab, dim)
        if init_vec is not None:
            with torch.no_grad():
                self.tok.weight.copy_(_to_t(init_vec, torch.float32))
        self.a_tbl = nn.Embedding(cells[0], dim)
        self.z_tbl = nn.Embedding(cells[1], dim)
        self.s_tbl = nn.Embedding(cells[2], dim)
        self.lw = nn.Parameter(torch.tensor([1.0, 0.35, 0.20, 0.10]))
        self.blocks = nn.ModuleList([Block(dim, heads, kv_heads, cells[0]) for _ in range(layers)])
        self.ln_f = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.tok.weight
        if gua_dyn:
            self.gua = GuaState(dim, layers, dim // heads, log_prior=log_prior)
            self.w_fast = nn.Parameter(torch.tensor(float(w_fast0)))
            m = np.asarray(gua_cell_map, dtype=np.int64)
            self.register_buffer("gua_cells", _to_t(m, torch.int64))

    def forward(self, ids, addr, zi, sun, is_zh):
        T = ids.shape[1]
        if self.use_ladder:
            x = (self.tok(ids) * self.lw[0] + self.a_tbl(addr) * self.lw[1]
                 + self.z_tbl(zi) * self.lw[2] + self.s_tbl(sun) * self.lw[3])
        else:
            x = self.tok(ids)
        qsts = None
        if self.gua_dyn:
            guas = self.gua_cells[addr]
            fast, slow, aux = self.gua(guas)
            self._last_gua = (fast, slow, aux, guas)
            x = x + self.w_fast * self.gua.state_proj(fast).to(x.dtype)
            qsts = [q(slow).to(x.dtype) for q in self.gua.qstate]
        dense, wide = build_masks(is_zh, T, device=x.device)
        for i, blk in enumerate(self.blocks):
            qst = qsts[i] if qsts is not None else None
            if self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(blk, x, dense, wide, addr, qst)
            else:
                x = blk(x, dense, wide, addr, qst)
        return self.head(self.ln_f(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters())
