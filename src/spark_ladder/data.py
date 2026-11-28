# -*- coding: utf-8 -*-
"""语料打包（预训练）与 SFT 样本编码。

预训练：datasets/text/*.txt -> uint32 token 缓存（.bin），
        按 bin 大小（或显式权重）采样，取 seq+1 窗口。
SFT：jsonl 里 {"messages":[{"role","content"}...]}，
     模板拼接后按 assistant 跨度做损失掩码，按 seq 打包。
"""
import glob
import json
import os

import numpy as np
import torch

from .vocab import encode_text

F = torch.nn.functional
CHAT = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]


def _to_t(a, dtype=None):
    a = np.ascontiguousarray(a)
    if dtype is None:
        kind = a.dtype.name
        dtype = {"float32": torch.float32, "float64": torch.float32,
                 "int64": torch.int64, "int32": torch.int32,
                 "bool": torch.bool}.get(kind, torch.float32)
    t = torch.frombuffer(bytearray(a.tobytes()), dtype=dtype)
    return t.reshape(tuple(int(x) for x in a.shape))


def ensure_cache(text_dir, cache_dir, ids, max_mb=800):
    """把 text_dir 下每个 .txt 编码成 uint32 .bin（已存在则跳过）。"""
    os.makedirs(cache_dir, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(text_dir, "*.txt"))):
        out = os.path.join(cache_dir, os.path.basename(p) + ".bin")
        if os.path.exists(out):
            continue
        with open(p, encoding="utf-8", errors="ignore") as fh:
            text = fh.read(max_mb * 1024 * 1024)
        enc = encode_text(text, ids)
        np.asarray(enc, dtype=np.uint32).tofile(out)
        print("cached %-24s chars=%d toks=%d" % (os.path.basename(p), len(text), len(enc)), flush=True)


class Corpus:
    """多 bin 的令牌池：按 bin 采样，再在 bin 内随机取窗口。"""

    def __init__(self, seq, tok_dir):
        self.seq = seq
        self.mm = {}
        self.bins = []
        for p in sorted(glob.glob(os.path.join(tok_dir, "*.bin"))):
            self.bins.append((p, os.path.getsize(p) // 4))
        self.total = sum(n for _, n in self.bins)
        self.weights = None  # np 数组；None = 按 bin 大小比例

    def _arr(self, path):
        a = self.mm.get(path)
        if a is None:
            a = np.memmap(path, dtype="<u4", mode="r")
            self.mm[path] = a
        return a

    def batch(self, b, rng):
        sizes = np.asarray([n for _, n in self.bins], dtype=np.float64)
        if self.weights is not None and self.weights.sum() > 0:
            probs = self.weights / self.weights.sum()
        else:
            probs = sizes / sizes.sum()
        rows = []
        for _ in range(b):
            bi = int(rng.choice(len(self.bins), p=probs))
            path, n = self.bins[bi]
            a = self._arr(path)
            hi = max(1, n - self.seq - 1)
            off = int(rng.integers(hi))
            rows.append(np.asarray(a[off:off + self.seq + 1], dtype=np.int64))
        return np.stack(rows)


def next_batch(corpus, lad, b, rng, device):
    ids_np = corpus.batch(b, rng).astype(np.int64)
    cur = ids_np[:, :-1]
    inp = _to_t(cur).to(device)
    tgt = _to_t(ids_np[:, 1:]).to(device)
    a = _to_t(lad["addr"][cur].astype(np.int64)).to(device)
    z = _to_t(lad["zi"][cur].astype(np.int64)).to(device)
    s = _to_t(lad["sun"][cur].astype(np.int64)).to(device)
    zh = np.asarray(lad["zh"][cur], dtype=bool)
    return inp, tgt, a, z, s, zh


def template(messages):
    """把多轮对话拼成一条带角色 token 的串。中间 assistant 轮不带 <|end|>。"""
    out = ""
    for m in messages:
        out += {"system": CHAT[0], "user": CHAT[1], "assistant": CHAT[2]}[m["role"]]
        out += m["content"]
        if m["role"] != "assistant":
            out += CHAT[3]
        elif m is messages[-1]:
            out += CHAT[3]
    return out


def encode_samples(rows, ids, max_len):
    """按 seq 打包 SFT 样本 -> (ids[B,L], mask[B,L])。

    mask=1 的位置是 assistant 的正文与最后一个 <|end|>。
    扫描必须在任何 role token 处停下，否则会把下一轮 user 内容
    误标成训练目标（目标 logit=-inf → mloss inf）。
    """
    chunks = []
    ids_e, ids_u, ids_a, ids_end = (ids[t] for t in CHAT)
    stop_set = {ids_e, ids_u, ids_a, ids_end}
    buf_ids, buf_mask = [], []
    for r in rows:
        seq = encode_text(template(r["messages"]), ids)
        mask = [0] * len(seq)
        i = 0
        last_end = -1
        while i < len(seq):
            if seq[i] == ids_a:
                i += 1
                while i < len(seq) and seq[i] not in stop_set:
                    mask[i] = 1
                    i += 1
                if i < len(seq) and seq[i] == ids_end:
                    last_end = i
            i += 1
        if last_end >= 0:
            mask[last_end] = 1
        seq = seq[:max_len]
        mask = mask[:max_len]
        if len(buf_ids) + len(seq) <= max_len:
            buf_ids += seq
            buf_mask += mask
        else:
            if len(buf_ids) > 32:
                chunks.append((buf_ids, buf_mask))
            buf_ids, buf_mask = list(seq), list(mask)
    if len(buf_ids) > 32:
        chunks.append((buf_ids, buf_mask))
    if not chunks:
        # 退化样本（编码后 <=32 token）：全 pad、全 mask=0，调用方按 mask.sum()<8 跳过
        chunks = [([ids["\n"]] * max_len, [0] * max_len)]
    rows_t = []
    for c, m in chunks:
        pad = max_len - len(c)
        rows_t.append((c + [ids["\n"]] * pad, m + [0] * pad))
    ids_np = np.stack([np.asarray(x[0], dtype=np.int64) for x in rows_t])
    msk_np = np.stack([np.asarray(x[1], dtype=np.int64) for x in rows_t])
    return ids_np, msk_np


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def sft_pack(rows, ids, max_len):
    return encode_samples(rows, ids, max_len)
