# -*- coding: utf-8 -*-
"""SFT（监督微调）：追加对话 token、扩展词表、只在 assistant 跨度上计损失。

关键机制（都是踩过的坑）：
  1. 追加式词表协议：4 个对话 token 从 next_id 往后追加，已有 token 的 id 不变，
     预训练词向量行继续有效；层级表按新 cell 扩张。
  2. 基座 ckpt 的扩展行数 = 目标词表 - ckpt 实际行数（而不是 - 基座词表），
     避免"预训练 ckpt + 一次 SFT 扩展"被二次叠加。
  3. 损失掩码扫描在任何 role token 处停下，否则会把下一轮 user 内容
     误当 assistant 目标（目标 logit=-inf → mloss inf）。
  4. --mask-role：把 <|system|>/<|user|>/<|assistant|> 的 logit 列置 -inf，
     模型只能从数据分布学角色切换，不会在回答中间吐出 role token；
     <|end|> 保留可发射。
"""
import argparse
import glob
import math
import os
import time

import numpy as np
import torch

from .data import CHAT, encode_samples, load_jsonl, _to_t
from .gua import addr_freq_prior, gua_cell_map
from .model import SparkLM, count_params
from .vocab import ladder_arrays, load_vocab

F = torch.nn.functional


def extend_vocab(vocab_csv):
    """追加 4 个对话 token -> (tokens, ids, cols, lad)。"""
    tokens, ids, cols = load_vocab(vocab_csv)
    for t in CHAT:
        if t not in ids:
            ids[t] = len(tokens)
            tokens.append(t)
            cols["addr"].append("sft-a%d" % ids[t])
            cols["zi"].append("sft-z%d" % ids[t])
            cols["sun"].append("sft-s%d" % ids[t])
            cols["lang"].append("en")
    lad = ladder_arrays(cols)
    return tokens, ids, cols, lad


def expand_state_dict(sd, target_tokens, lad, cols, seed=0):
    """把基座 state_dict 扩展到当前词表/层级尺寸（严格加载）。"""
    new = {}
    rng = torch.Generator().manual_seed(seed)
    for k, v in sd.items():
        if k in ("tok.weight", "head.weight"):
            rows = len(target_tokens) - v.shape[0]
            if rows > 0:
                w = torch.zeros(rows, v.shape[1])
                w.normal_(0, 0.02, generator=rng)
                new[k] = torch.cat([v, w], dim=0)
            else:
                new[k] = v
        elif k == "gua_cells":
            rows = lad["cells"][0] - v.shape[0]
            if rows > 0:
                tail = _to_t(gua_cell_map(cols)[v.shape[0]:], torch.int64)
                new[k] = torch.cat([v, tail], dim=0)
            else:
                new[k] = v
        elif k.endswith("attn.rel.weight"):
            rows = lad["cells"][0] - v.shape[0]
            w = torch.zeros(rows, v.shape[1])
            w.normal_(0, 0.02, generator=rng)
            new[k] = torch.cat([v, w], dim=0) if rows > 0 else v
        elif k in ("a_tbl.weight", "z_tbl.weight", "s_tbl.weight"):
            rows = lad["cells"][{"a": 0, "z": 1, "s": 2}[k[0]]] - v.shape[0]
            w = torch.zeros(rows, v.shape[1])
            w.normal_(0, 0.02, generator=rng)
            new[k] = torch.cat([v, w], dim=0) if rows > 0 else v
        else:
            new[k] = v
    return new


def make_model(tokens, cols, lad, device, gua_dyn=False, base_ckpt=None,
               dim=2048, layers=14, heads=16, kv_heads=4, vocab_csv=None):
    if not base_ckpt or not os.path.isfile(base_ckpt):
        raise SystemExit("base checkpoint not found: %s" % base_ckpt)
    model = SparkLM(vocab=len(tokens), dim=dim, layers=layers, heads=heads,
                    kv_heads=kv_heads, cells=lad["cells"], init_vec=None,
                    use_ladder=True, gua_dyn=gua_dyn,
                    log_prior=addr_freq_prior(vocab_csv) if gua_dyn else None,
                    gua_cell_map=gua_cell_map(cols) if gua_dyn else None)
    sd = torch.load(base_ckpt, map_location="cpu", weights_only=False)["model"]
    model.load_state_dict(expand_state_dict(sd, tokens, lad, cols, seed=0), strict=True)
    return model.to(device)


def lr_at(step, warm, total, peak, floor):
    if step < warm:
        return peak * step / max(1, warm)
    p = min(1.0, (step - warm) / max(1, total - warm))
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * p))


def _load_config(path):
    if not path:
        return {}
    cfg = {}
    for line in open(path, encoding="utf-8"):
        line = line.split("#", 1)[0].rstrip()
        if not line or ":" not in line:
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        if not v:
            continue
        if v.lower() in ("true", "false"):
            cfg[k] = v.lower() == "true"
        else:
            try:
                cfg[k] = int(v)
            except ValueError:
                try:
                    cfg[k] = float(v)
                except ValueError:
                    cfg[k] = v
    return cfg


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="")
    pre_args, _ = pre.parse_known_args()
    preset = _load_config(pre_args.config)

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="", help="YAML 参数预设（CLI 覆盖预设）")
    ap.add_argument("--root", default=".")
    ap.add_argument("--vocab", default=None)
    ap.add_argument("--base-ckpt", required=True, help="预训练 ckpt（ckpt/best.pt）")
    ap.add_argument("--data-files", nargs="+", required=True, help="训练 jsonl 列表")
    ap.add_argument("--eval-data", required=True, help="评测 jsonl")
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--floor", type=float, default=1e-6)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--keep-steps", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--gua", action="store_true")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--best-seed", type=float, default=0.0)
    ap.add_argument("--mask-role", action="store_true")
    ap.add_argument("--dim", type=int, default=2048)
    ap.add_argument("--layers", type=int, default=14)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv", type=int, default=4)
    ap.set_defaults(**preset)
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    vocab_csv = args.vocab or os.path.join(root, "vocab", "vocab_64k.csv")
    ckpt_dir = args.ckpt_dir or os.path.join(root, "sft_ckpt")
    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")

    tokens, ids, cols, lad = extend_vocab(vocab_csv)
    model = make_model(tokens, cols, lad, device, gua_dyn=args.gua,
                       base_ckpt=args.base_ckpt, dim=args.dim, layers=args.layers,
                       heads=args.heads, kv_heads=args.kv, vocab_csv=vocab_csv)
    print("params=%.1fM vocab=%d cells=%s" % (
        count_params(model) / 1e6, len(tokens), lad["cells"]), flush=True)

    train = []
    for f in args.data_files:
        train.extend(load_jsonl(f))
    eval_rows = load_jsonl(args.eval_data)

    ti, tm = encode_samples(train, ids, args.seq + 1)
    te, tm_eval = encode_samples(eval_rows, ids, args.seq + 1)

    role_ids = None
    if args.mask_role:
        role_ids = torch.tensor([ids[t] for t in CHAT[:3]], dtype=torch.long).to(device)
        print("mask-role ON: logit cols %s = -inf" % CHAT[:3], flush=True)
    n_train = len(ti)
    print("train packs=%d eval packs=%d eval_masked_tokens=%d"
          % (n_train, len(te), int(tm_eval.sum())), flush=True)

    os.makedirs(ckpt_dir, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    best = float("inf")
    rng = np.random.default_rng(2026)
    step = 0
    if args.resume:
        rd = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(rd["model"], strict=True)
        step = int(rd.get("step", 0))
        best = float(rd["best"]) if rd.get("best") is not None else (
            float(args.best_seed) if args.best_seed else float("inf"))
        print("resumed from %s: step=%d best=%.2f" % (args.resume, step, best), flush=True)
        if step >= args.steps:
            raise SystemExit("resume step %d already >= --steps %d" % (step, args.steps))

    micro = 0
    t0 = time.time()
    model.train()

    def fwd(cur, tgt, msk):
        inp = _to_t(cur).to(device)
        lab = _to_t(tgt).to(device)
        mk = _to_t(msk).to(device)
        a = _to_t(lad["addr"][cur].astype(np.int64)).to(device)
        z = _to_t(lad["zi"][cur].astype(np.int64)).to(device)
        s = _to_t(lad["sun"][cur].astype(np.int64)).to(device)
        zhb = np.asarray(lad["zh"][cur], dtype=bool)
        out = model(inp, a, z, s, zhb)
        if role_ids is not None:
            out.view(-1, out.shape[-1])[:, role_ids] = float("-inf")
        ce = F.cross_entropy(out.reshape(-1, out.shape[-1]).float(),
                             lab.reshape(-1), reduction="none").reshape_as(lab)
        denom = mk.sum().clamp(min=1.0)
        loss = torch.where(mk > 0, ce, torch.zeros_like(ce)).sum() / denom * args.accum
        return loss

    while step < args.steps:
        bi = rng.integers(n_train, size=args.bs)
        cur, tgt, msk = ti[bi, :-1], ti[bi, 1:], (tm[bi, :-1] & tm[bi, 1:]).astype(np.int64)
        loss = fwd(cur, tgt, msk)
        loss.backward()
        micro += 1
        if micro % args.accum == 0:
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            opt.param_groups[0]["lr"] = lr_at(step, args.warmup, args.steps, args.lr, args.floor)
            print("step %d/%d mloss %.4f lr %.2g elapsed %.0fs" % (
                step, args.steps, loss.item() / args.accum,
                opt.param_groups[0]["lr"], time.time() - t0), flush=True)
            if step > 0 and step % args.eval_every == 0:
                model.eval()
                with torch.no_grad():
                    ce2, tot = [], 0
                    for i in range(len(te)):
                        c, t = te[i:i + 1, :-1], te[i:i + 1, 1:]
                        m2 = (tm_eval[i:i + 1, :-1] & tm_eval[i:i + 1, 1:]).astype(np.int64)
                        inp = _to_t(c).to(device)
                        o = model(inp,
                                  _to_t(lad["addr"][c].astype(np.int64)).to(device),
                                  _to_t(lad["zi"][c].astype(np.int64)).to(device),
                                  _to_t(lad["sun"][c].astype(np.int64)).to(device),
                                  np.asarray(lad["zh"][c], dtype=bool))
                        if role_ids is not None:
                            o.view(-1, o.shape[-1])[:, role_ids] = float("-inf")
                        ce3 = F.cross_entropy(o.reshape(-1, o.shape[-1]).float(),
                                              _to_t(t).to(device).reshape(-1),
                                              reduction="none").reshape(1, -1)
                        m2t = _to_t(m2).to(device).float()
                        ce2.append(torch.where(m2t > 0, ce3, torch.zeros_like(ce3)) * m2t)
                        tot += m2.sum()
                mppl = math.exp(float(torch.cat(ce2, 1).sum()) / max(1, tot))
                print("step %d eval_masked_ppl %.2f (tok %d)" % (step, mppl, int(tot)), flush=True)
                if mppl < best:
                    best = mppl
                    torch.save({"step": step, "model": model.state_dict(), "best": best,
                                "cfg": vars(args), "vocab_extra": CHAT, "tokens": tokens},
                               os.path.join(ckpt_dir, "best.pt"))
                    print("sft best saved masked_ppl %.2f" % best, flush=True)
                model.train()
        if step > 0 and step % args.save_every == 0 and micro % args.accum == 0:
            ckpt = {"step": step, "model": model.state_dict(), "best": best,
                    "cfg": vars(args), "vocab_extra": CHAT, "tokens": tokens}
            torch.save(ckpt, os.path.join(ckpt_dir, "last.pt"))
            torch.save(ckpt, os.path.join(ckpt_dir, "step_%06d.pt" % step))
            if args.keep_steps > 0:
                for f in sorted(glob.glob(os.path.join(ckpt_dir, "step_*.pt")))[:-args.keep_steps]:
                    os.remove(f)
    print("DONE sft step %d best %.2f" % (step, best), flush=True)


if __name__ == "__main__":
    main()
