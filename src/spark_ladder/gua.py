# -*- coding: utf-8 -*-
"""卦动力学 v2：快/慢双卦状态机。

状态方程（float32，因果 HMM 约定：state_t 在 token_t 之前读取）：

    P = A / 7                      行随机的"变爻游走"（7 邻域含自身）
    f_{t+1} = 0.90 f_t + 0.10 P f_t + emit_f * onehot64(addr_t)   (快)
    g_{t+1} = 0.995 g_t + 0.005 P g_t + kappa (f_t - g_t)         (慢)
    fast_t  = softmax(f_t / tau_f)   -> 输入注入
    slow_t  = softmax(g_t / tau_g)   -> 注意力 Q 偏置 + 变化点发射

f_0 = g_0 = log(语料 addr 频率先验)（不是均匀 1/64）。
两个算子都严格保质量（P 行和为 1），只有收缩的差值模式塑造状态。
快状态半衰期约 7 token，慢状态约 140 token。

实现要点：P 对称可正交对角化，两个块算子都是 aI + bP，
所以 (aI+bP)^j = V diag((a + b d)^j) V^T 精确成立，
用特征分解 + FFT 因果卷积把 O(T) 的串行循环换成批量算子。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-4
DECAY_F, DIFF_F = 0.90, 0.10
DECAY_S, DIFF_S = 0.995, 0.005


def _as_t(arr):
    arr = np.asarray(arr)
    dt = {"float32": torch.float32, "float64": torch.float64,
          "int64": torch.int64, "int32": torch.int32}.get(str(arr.dtype), torch.float32)
    return torch.frombuffer(bytearray(arr.tobytes()), dtype=dt).reshape(arr.shape)


def build_change_adjacency(n=64):
    """变爻邻接：A[g,g'] = 1 当且仅当 g'==g 或 popcount(g xor g')==1。"""
    assert n == 64
    a = np.zeros((n, n), dtype=np.uint8)
    for g in range(n):
        a[g, g] = 1
        for bit in range(6):
            a[g, g ^ (1 << bit)] = 1
    assert a.sum(axis=1).max() == 7 and a.sum(axis=1).min() == 7
    assert (a == a.T).all()
    assert a.diagonal().sum() == n
    return a


def addr_freq_prior(vocab_csv, addr_col="addr", freq_col="freq"):
    """从词表 freq 列按 6 bit 卦码求和，返回 log 频率先验（64,）。"""
    import csv
    freq = np.zeros(64, dtype=np.float64)
    with open(vocab_csv, encoding="utf-8") as fh:
        sep = "\t" if fh.readline().count("\t") > 0 else ","
    with open(vocab_csv, encoding="utf-8") as fh:
        lines = fh.read().rstrip("\n").split("\n")
    hdr = lines[0].split(sep)
    ia, ifr = hdr.index(addr_col), hdr.index(freq_col)
    for line in lines[1:]:
        if not line:
            continue
        r = line.split(sep)
        a = (r[ia] or "").strip()
        if len(a) != 6 or any(c not in "01" for c in a):
            continue
        try:
            f = float(r[ifr])
        except ValueError:
            f = 0.0
        if f > 0:
            freq[int(a, 2)] += f
    freq[freq == 0] = EPS
    p = freq / freq.sum()
    return np.log(p).astype(np.float32)


def gua_cell_map(cols):
    """cell 索引 -> 卦码（与 vocab.ladder_arrays 的首次出现顺序一致）。"""
    seen, order = {}, []
    for v in cols["addr"]:
        if v not in seen:
            seen[v] = len(order)
            order.append(v)
    arr = np.zeros(len(order), dtype=np.int64)
    for i, v in enumerate(order):
        if len(v) == 6 and all(c in "01" for c in v):
            arr[i] = int(v, 2)
    return arr


class GuaState(nn.Module):
    """快/慢双卦状态机 + 输入/注意力/发射投影。"""

    def __init__(self, dim, layers, dh, log_prior=None):
        super().__init__()
        self.dim = dim
        self.layers = layers
        self.dh = dh
        # 可学习标量（规范 §2：emit_f / kappa / tau_f / tau_g）
        self.emit_f = nn.Parameter(torch.tensor(1.0))
        self.kappa = nn.Parameter(torch.tensor(0.05))
        self.tau_f = nn.Parameter(torch.tensor(1.0))
        self.tau_g = nn.Parameter(torch.tensor(1.0))
        # 输入注入：fast -> Linear(64, dim)
        self.state_proj = nn.Linear(64, dim, bias=True)
        # 注意力偏置：每层 slow -> Linear(64, dh)，小初始化
        self.qstate = nn.ModuleList([nn.Linear(64, dh, bias=False) for _ in range(layers)])
        for q in self.qstate:
            with torch.no_grad():
                q.weight.mul_(0.1)
        # 变化点发射头
        self.emission = nn.Linear(64, 64)
        p64 = build_change_adjacency(64).astype(np.float64) / 7.0
        d64, v64 = np.linalg.eigh(p64)
        self.register_buffer("walk", _as_t(p64.astype(np.float32)))
        self.register_buffer("eigval", _as_t(d64.astype(np.float32)))
        self.register_buffer("eigvec", _as_t(v64.astype(np.float32)))
        lp = log_prior if log_prior is not None else np.full(64, -np.log(64), dtype=np.float32)
        self.register_buffer("log_prior", _as_t(lp.astype(np.float32)))

    @staticmethod
    def _lti_conv(H, x):
        """因果 LTI 卷积（FFT）。H: (t,O,IN)，x: (b,t,IN)。"""
        t, O, IN = H.shape[0], H.shape[1], H.shape[2]
        b = x.shape[0]
        n = 2 * t - 1
        H, x = H.float(), x.float()
        hp = H.permute(1, 2, 0).reshape(O * IN, t).contiguous()
        xp = x.permute(0, 2, 1).unsqueeze(1).expand(b, O, IN, t).reshape(b, O * IN, t).contiguous()
        r = torch.fft.irfft(torch.fft.rfft(hp, n) * torch.fft.rfft(xp, n), n=n)
        r = r[:, :, : t - 1].reshape(b, O, IN, t - 1).permute(0, 3, 1, 2).sum(dim=3)
        out = torch.zeros(b, t, O, device=H.device, dtype=H.dtype)
        out[:, 1:] = r
        return out

    def forward_loop(self, addr_gua):
        """O(T) 串行参考实现（验证/回退用）。"""
        b, t = addr_gua.shape
        oh = F.one_hot(addr_gua, 64).to(torch.float32)
        pt = self.walk.t()
        f = self.log_prior.to(addr_gua.device).unsqueeze(0).expand(b, 64).contiguous()
        g = f.clone()
        fasts, slows = [], []
        for i in range(t):
            fasts.append(F.softmax(f / self.tau_f.clamp(min=1e-3), dim=-1))
            slows.append(F.softmax(g / self.tau_g.clamp(min=1e-3), dim=-1))
            fn = DECAY_F * f + DIFF_F * (f @ pt) + self.emit_f * oh[:, i]
            gn = DECAY_S * g + DIFF_S * (g @ pt) + self.kappa * (f - g)
            f, g = fn, gn
        return torch.stack(fasts, dim=1), torch.stack(slows, dim=1), self.emission(torch.stack(slows, dim=1))

    def forward(self, addr_gua):
        """向量化 HMM：块下三角 LTI + FFT 卷积。与 forward_loop 数学等价。"""
        b, t = addr_gua.shape
        dev = addr_gua.device
        d = self.eigval.to(dev)
        V = self.eigvec.to(dev)
        Vt = V.transpose(-1, -2)
        f0 = self.log_prior.to(dev)
        oh = F.one_hot(addr_gua, 64).to(torch.float32)
        jt = torch.arange(t, device=dev, dtype=V.dtype)
        fast_base = DECAY_F + DIFF_F * d
        slow_base = (DECAY_S - self.kappa) + DIFF_S * d

        def _powers_eigen(base):
            diag = base.unsqueeze(0).pow(jt.unsqueeze(1))
            return (diag.unsqueeze(1) * V.unsqueeze(0)) @ Vt.unsqueeze(0)

        with torch.no_grad():
            H11 = _powers_eigen(fast_base)
            P11 = H11 @ f0
            C11 = self._lti_conv(H11, oh).to(P11.dtype)
        f = P11.unsqueeze(0).expand(b, t, 64) + self.emit_f * C11
        H22 = _powers_eigen(slow_base)
        P22 = H22 @ f0
        C22 = self._lti_conv(H22, self.kappa * f)
        g = P22.unsqueeze(0).expand(b, t, 64) + C22
        out_dt = f0.dtype
        fast_seq = F.softmax(f / self.tau_f.clamp(min=1e-3), dim=-1).to(out_dt)
        slow_seq = F.softmax(g / self.tau_g.clamp(min=1e-3), dim=-1).to(out_dt)
        return fast_seq, slow_seq, self.emission(slow_seq)


def change_mask(addr_gua):
    """变化点掩码：change_t = (addr_t != addr_{t-1})，t=0 为 0。"""
    ch = torch.zeros_like(addr_gua, dtype=torch.float32)
    if addr_gua.shape[1] > 1:
        ch[:, 1:] = (addr_gua[:, 1:] != addr_gua[:, :-1]).to(torch.float32)
    return ch
