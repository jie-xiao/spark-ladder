# -*- coding: utf-8 -*-
"""评估：SFT 掩码 PPL + 裸续写探针。

掩码 PPL：只在 assistant 跨度上计算交叉熵（与 sft.py 训练口径一致）。
续写探针：给一段前文，直接让模型往下写（不加任何对话模板），
用于检查"基础续写能力"是否被 SFT 的对话分布侵蚀。
这是本项目最容易被 SFT 掩盖的退化点：所有 SFT 样本都是
user→assistant 两轮，裸续写完全没有监督信号。
"""
import argparse
import math

import numpy as np
import torch

from .data import CHAT, _to_t, encode_samples, load_jsonl
from .sft import extend_vocab, make_model

F = torch.nn.functional


def load_model_for_eval(ckpt_path, vocab_csv, device="cpu"):
    d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = d["model"]
    gua_dyn = "w_fast" in sd
    cfg = d.get("cfg", {}) or {}
    dim = int(cfg.get("dim", 2048))
    layers = int(cfg.get("layers", 14))
    heads = int(cfg.get("heads", 16))
    kv = int(cfg.get("kv", cfg.get("kv_heads", 4)))
    tokens, ids, cols, lad = extend_vocab(vocab_csv)
    if d.get("tokens"):
        tokens = list(d["tokens"])
        ids = {t: i for i, t in enumerate(tokens)}
    model = make_model(tokens, cols, lad, device, gua_dyn=gua_dyn,
                       base_ckpt=ckpt_path, dim=dim, layers=layers,
                       heads=heads, kv_heads=kv, vocab_csv=vocab_csv)
    model.eval()
    return model, tokens, ids, lad


def masked_ppl(model, rows, ids, lad, device="cpu"):
    ids_np, msk_np = encode_samples(rows, ids, 2049)
    ce_all, tot = [], 0
    with torch.no_grad():
        for i in range(len(ids_np)):
            c, t = ids_np[i:i + 1, :-1], ids_np[i:i + 1, 1:]
            m = (msk_np[i:i + 1, :-1] & msk_np[i:i + 1, 1:]).astype(np.int64)
            o = model(_to_t(c).to(device),
                      _to_t(lad["addr"][c].astype(np.int64)).to(device),
                      _to_t(lad["zi"][c].astype(np.int64)).to(device),
                      _to_t(lad["sun"][c].astype(np.int64)).to(device),
                      np.asarray(lad["zh"][c], dtype=bool))
            ce = F.cross_entropy(o.reshape(-1, o.shape[-1]).float(),
                                 _to_t(t).to(device).reshape(-1), reduction="none").reshape(1, -1)
            mt = _to_t(m).to(device).float()
            ce_all.append(torch.where(mt > 0, ce, torch.zeros_like(ce)) * mt)
            tot += m.sum()
    return math.exp(float(torch.cat(ce_all, 1).sum()) / max(1, tot)), int(tot)


@torch.no_grad()
def continue_text(model, ids, lad, prompt, n_tokens=80, temp=0.0, device="cpu"):
    """裸续写：不加对话模板，直接前缀续写。temp=0 为贪心。"""
    from .vocab import encode_text
    inv = {v: k for k, v in ids.items()}
    cur = np.array(encode_text(prompt, ids), dtype=np.int64)[None, :]   # (1, T)
    out = []
    for i in range(n_tokens):
        a = lad["addr"][cur]; z = lad["zi"][cur]; s = lad["sun"][cur]
        zh = np.asarray(lad["zh"][cur], dtype=bool)
        logits = model(_to_t(cur).to(device), _to_t(a).to(device),
                       _to_t(z).to(device), _to_t(s).to(device), zh)[0, -1]
        if temp <= 0:
            nxt = int(torch.argmax(logits))
        else:
            nxt = int(torch.multinomial(torch.softmax(logits / temp, -1), 1))
        if nxt == ids.get("<unk>", -1) and i > 5:
            break
        cur = np.concatenate([cur, np.array([[nxt]], dtype=np.int64)], axis=1)
        out.append(nxt)
    return "".join(inv.get(int(x), "<UNK>") for x in out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--eval-data", default="")
    ap.add_argument("--prompt", default="", help="续写探针前文；留空只算 PPL")
    ap.add_argument("--n-tokens", type=int, default=80)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model, tokens, ids, lad = load_model_for_eval(args.ckpt, args.vocab, args.device)
    print("vocab=%d cells=%s" % (len(tokens), lad["cells"]), flush=True)
    if args.eval_data:
        rows = load_jsonl(args.eval_data)
        ppl, tok = masked_ppl(model, rows, ids, lad, args.device)
        print("masked_ppl=%.2f tokens=%d" % (ppl, tok), flush=True)
    if args.prompt:
        print("continuation:", continue_text(model, ids, lad, args.prompt,
                                             args.n_tokens, args.temp, args.device)[:400],
              flush=True)


if __name__ == "__main__":
    main()
