# -*- coding: utf-8 -*-
"""词向量初始化：阶梯质心 -> 平铺到 dim。

两种来源，按优先级：
  1. 预计算向量文件 vectors.f32 + vectors_meta.json（每 token 一行，低维质心）
  2. 词表自带 gloss/align 列：同一共享义键下的 token 共用一个质心
     （中文词与它的英文等价词落在同一簇，这是跨语言共享的语义键）

没有以上信息时退回随机初始化（README 中说明这是 baseline 设置）。
"""
import json
import os

import numpy as np


def _tile(V, dim, n_vocab, seed=0):
    src = V.shape[1]
    if dim < src:
        out = V[:, :dim].copy()
    else:
        blocks = dim // src
        out = np.concatenate([V] * blocks, axis=1)
        rem = dim - src * blocks
        if rem:
            rng = np.random.default_rng(seed)
            extra = rng.standard_normal((V.shape[0], rem)).astype(np.float32) * 0.02
            out = np.concatenate([out, extra], axis=1)
    if out.shape[0] < n_vocab:
        pad = np.zeros((n_vocab - out.shape[0], dim), dtype=np.float32)
        out = np.concatenate([out, pad], axis=0)
    out = out[:n_vocab]
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return np.ascontiguousarray(out / norms * (dim ** 0.5 * 0.02), dtype=np.float32)


def load_vectors(path, dim):
    """读 vectors.f32（<f4 一行一个 token 的质心）+ meta -> (n, src)。"""
    vec = os.path.join(path, "vectors.f32")
    meta = os.path.join(path, "vectors_meta.json")
    if not (os.path.isfile(vec) and os.path.isfile(meta)):
        return None
    m = json.load(open(meta, encoding="utf-8"))
    src = int(m.get("dim", 64))
    raw = np.fromfile(vec, dtype="<f4")
    return raw[: (raw.size // src) * src].reshape(-1, src)


def gloss_centroids(vocab_csv, n_vocab):
    """按 gloss/align 共享键分组，生成每 token 的质心（低维随机键向量）。"""
    with open(vocab_csv, encoding="utf-8") as fh:
        lines = fh.read().rstrip("\n").split("\n")
    sep = "\t" if "\t" in lines[0] else ","
    hdr = lines[0].split(sep)
    col = {k: i for i, k in enumerate(hdr)}
    keys = []
    for line in lines[1:]:
        if not line:
            continue
        r = line.split(sep)
        k = ""
        for name in ("gloss", "align"):
            if name in col and col[name] < len(r):
                k = (r[col[name]] or "").strip()
                if k:
                    break
        keys.append(k)
    keys = keys[:n_vocab]
    groups = {}
    rng = np.random.default_rng(0)
    dim_src = 64
    for k in keys:
        if k not in groups:
            groups[k] = rng.standard_normal(dim_src).astype(np.float32)
    V = np.stack([groups.get(k, groups.get("", np.zeros(dim_src, dtype=np.float32)))
                  for k in keys]) if keys else np.zeros((n_vocab, dim_src), dtype=np.float32)
    return V


def build_init(vocab_csv, n_vocab, dim, vec_dir=None):
    """按优先级构造初始化向量（n_vocab, dim）；全部缺失时返回 None。"""
    if vec_dir:
        V = load_vectors(vec_dir, dim)
        if V is not None:
            return _tile(V, dim, n_vocab)
    if vocab_csv and os.path.isfile(vocab_csv):
        try:
            V = gloss_centroids(vocab_csv, n_vocab)
            return _tile(V, dim, n_vocab)
        except Exception:
            return None
    return None
