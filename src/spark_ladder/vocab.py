# -*- coding: utf-8 -*-
"""词表加载、阶梯数组构建、文本编码。

vocab CSV 至少包含列：id, token, lang, addr, zi, sun
（id 用于排序校验；addr/zi/sun 为阶梯层级码，可缺省由 deriv 补齐）

阶梯定义
--------
addr  6 bit 卦码（0..63）：gua_up x gua_dn，即上卦 x 下卦
zi    addr x anchor slot：同一卦内可互换的词集（可互换集）
sun   zi x tier band：需要多宽注意力窗口的层级带

lang  zh / en / code：zh 行走宽窗分段注意力，其余走稠密窗口
"""
import os


def load_vocab(csv_path):
    """读取词表 CSV -> (tokens, ids, cols)。

    cols 只保留训练需要的四个字段：addr / zi / sun / lang。
    兼容制表符与逗号分隔；自动跳过重复 token 与空行。
    """
    with open(csv_path, encoding="utf-8") as fh:
        lines = fh.read().rstrip("\n").split("\n")
    sep = "\t" if "\t" in lines[0] else ","
    hdr = lines[0].split(sep)
    col = {name: i for i, name in enumerate(hdr)}
    tokens, ids = [], {}
    addr, zi, sun, lang = [], [], [], []
    for line in lines[1:]:
        if not line:
            continue
        r = line.split(sep)
        t = r[col["token"]]
        if not t or t in ids:
            continue
        ids[t] = len(tokens)
        tokens.append(t)
        addr.append((r[col["addr"]] if "addr" in col else "").strip())
        zi.append((r[col["zi"]] if "zi" in col else "").strip())
        sun.append((r[col["sun"]] if "sun" in col else "").strip())
        lang.append((r[col["lang"]] if "lang" in col else "").strip())
    specials = ["<unk>", "\n", " "]
    for s in specials:
        if s not in ids:
            ids[s] = len(tokens)
            tokens.append(s)
            addr.append("")
            zi.append("")
            sun.append("")
            lang.append("")
    return tokens, ids, {"addr": addr, "zi": zi, "sun": sun, "lang": lang}


def _cell_index(vals):
    """层级码 -> (连续索引数组, cell 数)。首次出现顺序，稳定。"""
    m = {}
    idx = []
    for v in vals:
        c = m.get(v)
        if c is None:
            c = len(m)
            m[v] = c
        idx.append(c)
    samples = list(m.keys())
    return idx, len(m), samples


def ladder_arrays(cols):
    """构建 addr/zi/sun 索引数组与语言掩码。

    返回：
      addr / zi / sun  int64 数组（长度 = 词表大小）
      zh               bool 数组（lang == "zh"）
      cells            (n_addr, n_zi, n_sun) 三个 cell 数
      vocab            每级 code 的样例值（调参/调试用）
    """
    import numpy as np
    a_idx, n_a, a_vocab = _cell_index(cols["addr"])
    z_idx, n_z, z_vocab = _cell_index(cols["zi"])
    s_idx, n_s, s_vocab = _cell_index(cols["sun"])
    is_zh = np.fromiter(
        (l == "zh" for l in cols["lang"]), dtype=bool, count=len(cols["lang"]))
    return {
        "addr": np.asarray(a_idx, dtype=np.int64),
        "zi": np.asarray(z_idx, dtype=np.int64),
        "sun": np.asarray(s_idx, dtype=np.int64),
        "zh": is_zh,
        "cells": (n_a, n_z, n_s),
        "vocab": {"addr": a_vocab, "zi": z_vocab, "sun": s_vocab},
    }


_ASCII_WORD = set("-_./'")
_ASCII_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") | _ASCII_WORD


def encode_text(text, ids, max_word=16):
    """贪心最长匹配编码。

    - ASCII 连续字符优先整体成词（未命中再退化到单字符）
    - 中日韩字符按最长匹配（最多 max_word 个字符）
    - 未命中 -> <unk>
    """
    unk = ids.get("<unk>", 0)
    nl = ids.get("\n", unk)
    sp = ids.get(" ", unk)
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\n":
            out.append(nl)
            i += 1
            continue
        if c == " ":
            j = i + 1
            while j < n and text[j] == " ":
                j += 1
            out.append(sp)
            i = j
            continue
        if c in _ASCII_OK:
            j = i + 1
            while j < n and text[j] in _ASCII_OK:
                j += 1
            w = text[i:j]
            v = ids.get(w)
            if v is None:
                v = ids.get(w.lower())
            if v is None and len(w) > 1:
                v = ids.get(w.capitalize())
            if v is not None:
                out.append(v)
                i = j
                continue
            out.append(ids.get(c, unk))
            i += 1
            continue
        lim = min(max_word, n - i)
        hit = None
        for L in range(lim, 0, -1):
            v = ids.get(text[i:i + L])
            if v is not None:
                hit = (v, L)
                break
        if hit is None:
            out.append(unk)
            i += 1
        else:
            out.append(hit[0])
            i += hit[1]
    return out
