# -*- coding: utf-8 -*-
"""预训练：bf16 AdamW + 余弦学习率 + 阶梯组独立学习率。

分组学习率（三组）：
  dense   -> 余弦调度
  ladder  -> 余弦 x b_mult（B 空间先验组，逐步退火）
  gua     -> 余弦 x 0.1（卦动力学组）

--target-ppl 打开 P 控制器：当 eval PPL 逼近目标值时
b_mult 按 dist 比例衰减（趋近目标 -> 先验快速退火到 0）；
PPL 回弹则保持（棘轮，不回涨）。
"""
import argparse
import glob
import math
import os

import numpy as np
import torch

from .data import Corpus, ensure_cache, next_batch
from .gua import addr_freq_prior, gua_cell_map
from .model import SparkLM, count_params
from .vocab import ladder_arrays, load_vocab

F = torch.nn.functional


def lr_at(step, warm, total, peak, floor):
    if step < warm:
        return peak * step / max(1, warm)
    p = min(1.0, (step - warm) / max(1, total - warm))
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * p))


def autocast_ctx():
    import contextlib
    if torch.cuda.is_available():
        try:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        except TypeError:
            return torch.cuda.amp.autocast(dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _load_config(path):
    """极简 YAML 预设读取（只支持 key: value 与注释），避免强依赖 pyyaml。"""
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
    ap.add_argument("--root", default=".", help="数据根目录")
    ap.add_argument("--vocab", default=None, help="vocab CSV 路径（默认 root/vocab/vocab_64k.csv）")
    ap.add_argument("--dim", type=int, default=2048)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ladder-lr-mult", type=float, default=0.25)
    ap.add_argument("--target-ppl", type=float, default=0.0)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--plateau-evals", type=int, default=3)
    ap.add_argument("--bin-weights", default="")
    ap.add_argument("--rebaseline", action="store_true")
    ap.add_argument("--tok-dir", type=str, default="")
    ap.add_argument("--cache-mb", type=int, default=800)
    ap.add_argument("--no-ladder", action="store_true")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--gua-dynamics", action="store_true")
    ap.add_argument("--gua-aux-w", type=float, default=0.1)
    ap.add_argument("--gua-fast-w", type=float, default=0.1)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--ckpt", type=str, default="")
    ap.set_defaults(**preset)
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    vocab_csv = args.vocab or os.path.join(root, "vocab", "vocab_64k.csv")
    text_dir = os.path.join(root, "datasets", "text")
    tok_cache = args.tok_dir or os.path.join(root, "tokcache")
    ckpt_dir = args.ckpt or os.path.join(root, "ckpt")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens, ids, cols = load_vocab(vocab_csv)
    ensure_cache(text_dir, tok_cache, ids, args.cache_mb)
    lad = ladder_arrays(cols)
    corpus = Corpus(args.seq, tok_cache)
    rng = np.random.default_rng(7)

    print("vocab=%d bins=%d tokens_available=%dM cells=%s device=%s"
          % (len(tokens), len(corpus.bins), corpus.total // 10 ** 6, lad["cells"], device), flush=True)
    if args.bin_weights:
        bw = {}
        for part in args.bin_weights.split(","):
            k, v = part.split(":")
            bw[k.strip()] = float(v)
        vec = np.zeros(len(corpus.bins))
        for i, (p, n) in enumerate(corpus.bins):
            for k, v in bw.items():
                if k in os.path.basename(p):
                    vec[i] += v
        if vec.sum() <= 0:
            raise SystemExit("bin-weights matched no bins: %s" % args.bin_weights)
        corpus.weights = vec
        print("bin sampling mix: " + ", ".join(
            "%s %.0f%%" % (os.path.basename(p), 100.0 * vec[i] / vec.sum())
            for i, (p, _) in enumerate(corpus.bins)), flush=True)

    init = None
    if not args.random_init:
        from .init import build_init
        init = build_init(vocab_csv, len(tokens), args.dim,
                          vec_dir=os.path.join(root, "vocab"))
    log_prior, gua_map = None, None
    if args.gua_dynamics:
        log_prior = addr_freq_prior(vocab_csv)
        gua_map = gua_cell_map(cols)
    model = SparkLM(len(tokens), args.dim, args.layers, args.heads, args.kv_heads,
                    lad["cells"], init_vec=init, use_ladder=not args.no_ladder,
                    gua_dyn=args.gua_dynamics, log_prior=log_prior,
                    gua_cell_map=gua_map, w_fast0=args.gua_fast_w).to(device)
    print("params=%.1fM ladder=%s gua_dyn=%s" % (
        count_params(model) / 1e6, model.use_ladder, model.gua_dyn), flush=True)

    ladder_suffixes = ("rel.weight", "a_tbl.weight", "z_tbl.weight", "s_tbl.weight", "lw")
    named = list(model.named_parameters())
    ladder_params = [p for n, p in named if n.endswith(ladder_suffixes)]
    gua_params = list(model.gua.parameters()) + [model.w_fast] if args.gua_dynamics else []
    gua_ids = set(id(p) for p in gua_params)
    dense_params = [p for n, p in named if not n.endswith(ladder_suffixes) and id(p) not in gua_ids]
    groups = [{"params": dense_params, "lr": args.lr},
              {"params": ladder_params, "lr": args.lr * args.ladder_lr_mult}]
    if gua_params:
        groups.append({"params": gua_params, "lr": args.lr * 0.1})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.1)
    per_step = args.seq * args.bs * args.accum
    total = args.steps if args.steps > 0 else int(corpus.total * args.epochs / per_step)
    warm = max(10, int(total * 0.02))
    lr_floor = args.lr / 3.0
    print("steps=%d warmup=%d tokens/step=%d" % (total, warm, per_step), flush=True)
    step0 = 0

    os.makedirs(ckpt_dir, exist_ok=True)
    best = float("inf")
    import time
    t0 = time.time()
    step = 0
    b_mult = args.ladder_lr_mult
    prev_dist = None
    b_mult_saved = args.ladder_lr_mult
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        cur = model.state_dict()
        msd = dict(ck["model"])
        for k in cur:
            if k not in msd:
                msd[k] = cur[k]
        model.load_state_dict(msd)
        del msd
        start = int(ck.get("step", 0))
        best = float(ck.get("best", float("inf")))
        if args.rebaseline:
            best = float("inf")
        b_mult_saved = float(ck.get("b_mult", args.ladder_lr_mult))
        prev_dist = ck.get("prev_dist")
        opt.load_state_dict(ck["opt"])
        step = start
        del ck
        print("resumed from %s at step %d (best ppl %.2f, b_mult %.4f)"
              % (args.resume, step, best, b_mult_saved), flush=True)
        step0 = step
        total = step0 + (args.steps if args.steps > 0 else int(corpus.total * args.epochs / per_step))
        warm = step0 + max(10, int((total - step0) * 0.02))
    b_mult = b_mult_saved
    no_improve = 0
    ppl_hist = []
    mean_stall = 0

    seen = step * per_step
    while step < total:
        opt.zero_grad(set_to_none=True)
        run = 0.0
        for _ in range(args.accum):
            inp, tgt, a, z, s, zh = next_batch(corpus, lad, args.bs, rng, device)
            with autocast_ctx():
                logits = model(inp, a, z, s, zh)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                       tgt.reshape(-1)) / args.accum
                if args.gua_dynamics:
                    _, _, aux, guas = model._last_gua
                    ch = torch.zeros(inp.shape[0], inp.shape[1], device=inp.device)
                    ch[:, 1:] = (guas[:, 1:] != guas[:, :-1]).to(ch.dtype)
                    ce = F.cross_entropy(aux.reshape(-1, 64), guas.reshape(-1),
                                         reduction="none").view(ch.shape)
                    loss = loss + args.gua_aux_w * ((ce * ch).mean() / ch.mean().clamp(min=1.0))
            loss.backward()
            run += float(loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        dense_lr = lr_at(step - step0, warm - step0, total - step0, args.lr, lr_floor)
        opt.param_groups[0]["lr"] = dense_lr
        opt.param_groups[1]["lr"] = dense_lr * b_mult
        if len(opt.param_groups) > 2:
            opt.param_groups[2]["lr"] = dense_lr * 0.1
        opt.step()
        seen += per_step
        step += 1
        if step % args.eval_every == 0 or step == total:
            ev = 0.0
            ev_zh = 0.0; n_zh = 0.0; ev_en = 0.0; n_en = 0.0
            evr = np.random.default_rng(1234)
            with torch.no_grad():
                for _ in range(8):
                    inp, tgt, a, z, s, zh = next_batch(corpus, lad, args.bs, evr, device)
                    lg = model(inp, a, z, s, zh)
                    lp = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]),
                                         tgt.reshape(-1), reduction="none")
                    ev += float(lp.mean().item())
                    zb = torch.frombuffer(bytearray(np.asarray(zh, dtype=np.uint8).tobytes()),
                                          dtype=torch.uint8).reshape(-1) > 0
                    zb = zb.to(lp.device)
                    ev_zh += float(lp[zb].sum().item()); n_zh += float(zb.sum().item())
                    ev_en += float(lp[~zb].sum().item()); n_en += float((~zb).sum().item())
            ev /= 8.0
            pzh = ev_zh / max(n_zh, 1.0)
            pen = ev_en / max(n_en, 1.0)
            el = time.time() - t0
            gua_msg = ""
            if args.gua_dynamics:
                fast, slow, aux, guas = model._last_gua

                def _ent(x):
                    x = x.clamp_min(1e-12)
                    return float((-(x * x.log()).sum(-1).mean()).item())

                ch = (guas[:, 1:] != guas[:, :-1])
                if ch.any():
                    chacc = float((aux.argmax(-1)[:, 1:] == guas[:, 1:])[ch].float().mean().item())
                else:
                    chacc = 0.0
                gua_msg = " fent %.2f sent %.2f chacc %.3f" % (_ent(fast), _ent(slow), chacc)
            if args.target_ppl > 0:
                dist = abs(math.exp(ev) - args.target_ppl)
                if prev_dist is not None and dist < prev_dist:
                    b_mult = max(b_mult * (dist / prev_dist), 1e-6)
                    print("p-ctl: improve dist %.2f -> %.2f, b_mult -> %.6f"
                          % (prev_dist, dist, b_mult), flush=True)
                prev_dist = dist
            print("step %d/%d loss %.3f eval %.3f ppl %.2f zh %.2f en %.2f %.0f tok %.0f tok/s lr %.4f bmult %.4f%s"
                  % (step, total, run / args.accum, ev, math.exp(ev), math.exp(pzh),
                     math.exp(pen), seen, seen / max(el, 1e-6),
                     lr_at(step - step0, warm - step0, total - step0, args.lr, lr_floor),
                     b_mult, gua_msg), flush=True)
            if math.exp(ev) < best:
                best = math.exp(ev)
                no_improve = 0
                torch.save({"step": step, "model": model.state_dict(), "cfg": vars(args),
                            "opt": opt.state_dict(), "best": best,
                            "b_mult": b_mult, "prev_dist": prev_dist},
                           os.path.join(ckpt_dir, "best.pt"))
                print("best checkpoint saved at step %d ppl %.2f" % (step, best), flush=True)
            else:
                no_improve += 1
                if args.patience > 0 and no_improve >= args.patience:
                    print("plateau stop: ppl no better than %.2f for %d evals; halt at %d"
                          % (best, no_improve, step), flush=True)
                    break
            ppl_hist.append(math.exp(ev))
            if len(ppl_hist) >= 20:
                m_prev = sum(ppl_hist[-20:-10]) / 10.0
                m_now = sum(ppl_hist[-10:]) / 10.0
                if m_now < m_prev - 1.0:
                    mean_stall = 0
                else:
                    mean_stall += 1
                    print("mean-plateau watch: %.2f -> %.2f (stall %d/%d)"
                          % (m_prev, m_now, mean_stall, args.plateau_evals), flush=True)
                if args.plateau_evals > 0 and mean_stall >= args.plateau_evals:
                    print("mean-plateau stop: halt at %d" % step, flush=True)
                    break
        if step % args.save_every == 0 or step == total:
            torch.save({"step": step, "model": model.state_dict(), "cfg": vars(args),
                        "opt": opt.state_dict(), "best": best,
                        "b_mult": b_mult, "prev_dist": prev_dist},
                       os.path.join(ckpt_dir, "last.pt"))
    torch.save({"step": step, "model": model.state_dict(), "cfg": vars(args),
                "opt": opt.state_dict(), "best": best,
                "b_mult": b_mult, "prev_dist": prev_dist},
               os.path.join(ckpt_dir, "last.pt"))
    print("DONE pretrain step %d best %.2f" % (step, best), flush=True)


if __name__ == "__main__":
    main()
