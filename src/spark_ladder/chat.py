# -*- coding: utf-8 -*-
"""本地对话 REPL（CPU 也能跑，速度取决于模型大小）。

用法：
  python -m spark_ladder.chat --ckpt sft_ckpt/best.pt --vocab vocab/vocab_64k.csv

对话模板：
  <|system|>system<|end|><|user|>问题<|end|><|assistant|>回答<|end|>
生成到 <|end|> 停止。
"""
import argparse
import sys
import time

import numpy as np
import torch

from .data import CHAT, _to_t
from .evaluate import load_model_for_eval
from .vocab import encode_text

MAX_CTX = 2048
DEFAULT_SYSTEM = "你是一个中文助手，回答简洁、自然、有条理，用用户所用的语言回复。"


def build_prompt(messages, system, ids):
    seq = []
    if system:
        seq += [ids["<|system|>"]] + encode_text(system, ids) + [ids[CHAT[3]]]
    for m in messages:
        rid = ids[CHAT[2]] if m.get("role") == "assistant" else ids[CHAT[1]]
        seq += [rid] + encode_text(m.get("content", ""), ids)
        if m.get("role") != "assistant":
            seq.append(ids[CHAT[3]])
    seq.append(ids[CHAT[2]])
    return np.asarray(seq, dtype=np.int64)


@torch.no_grad()
def generate(model, tokens, ids, lad, messages, system, max_new=256,
             temperature=0.8, top_k=50, device="cpu", stream=True, mask_role=True):
    ids_np = build_prompt(messages, system, ids)[None, :]   # (1, T)
    if len(ids_np) >= MAX_CTX:
        ids_np = ids_np[-MAX_CTX + 1:]
    end_id = ids[CHAT[3]]
    out = []
    t0 = time.time()
    for _ in range(max_new):
        cur = ids_np[:, -MAX_CTX:]
        out_logits = model(_to_t(cur).to(device),
                           _to_t(lad["addr"][cur].astype(np.int64)).to(device),
                           _to_t(lad["zi"][cur].astype(np.int64)).to(device),
                           _to_t(lad["sun"][cur].astype(np.int64)).to(device),
                           np.asarray(lad["zh"][cur], dtype=bool))[0, -1]
        logits = out_logits.float()
        if mask_role:
            # 训练时若开了 --mask-role，推理也应屏蔽角色 token 的发射，
            # 否则模型会在回答中间吐出 <|user|> 之类的结构 token
            for t in CHAT[:3]:
                if t in ids:
                    logits[ids[t]] = float("-inf")
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.numel()))
            logits[logits < v[-1]] = float("-inf")
        probs = torch.softmax(logits / max(temperature, 1e-4), dim=-1)
        nxt = int(torch.multinomial(probs, 1))
        if nxt == end_id:
            break
        ids_np = np.concatenate([ids_np, np.array([[nxt]], dtype=np.int64)], axis=1)
        out.append(nxt)
        if stream and nxt < len(tokens):
            sys.stdout.write(tokens[nxt])
            sys.stdout.flush()
    text = "".join(tokens[t] for t in out if t < len(tokens))
    return text, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--system", default=DEFAULT_SYSTEM)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--no-mask-role", action="store_true",
                    help="不屏蔽 <|system|>/<|user|>/<|assistant|> 的发射")
    args = ap.parse_args()

    model, tokens, ids, lad = load_model_for_eval(args.ckpt, args.vocab, args.device)
    print("[chat] ready. Ctrl-C 退出。", flush=True)
    history = []
    while True:
        try:
            q = input("\n用户> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/clear", "/reset"):
            history = []
            print("[已清空上下文]")
            continue
        history.append({"role": "user", "content": q})
        print("助手> ", end="", flush=True)
        ans, dt = generate(model, tokens, ids, lad, history, args.system,
                           args.max_new, args.temperature, args.top_k, args.device,
                           mask_role=not args.no_mask_role)
        if not ans.strip():
            print("[空回答]")
        print("\n[%.1fs 生成 %d 字]" % (dt, len(ans)))
        history.append({"role": "assistant", "content": ans})


if __name__ == "__main__":
    main()
