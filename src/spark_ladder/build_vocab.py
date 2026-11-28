# -*- coding: utf-8 -*-
"""参考词表构建：把"词频 + 共享义键"变成带阶梯编码的 vocab CSV。

输入（TSV 或 CSV，列名任意顺序）：token, gloss(可选), lang(可选), freq(必需)
输出列：id, token, lang, freq, tier, addr, gua_up, gua_dn, zi, sun

阶梯构造（确定性，无随机）：
  addr   6 bit 卦码 = 共享义键簇 -> 按簇总频排序后分到 64 组
         （簇内 token 共享同一个 6 bit 码；这就是"哪些词该被一起看待"的先验）
  gua_up/gua_dn  = addr 的高 3 bit / 低 3 bit（上卦 / 下卦）
  zi     = addr + "-" + 簇内按频率排名的 slot（可互换集）
  sun    = zi + "-" + 频率档（tier band，1 最高）

没有 gloss 时退化为"字符二元组簇"，保证任何词表都能跑通。
"""
import argparse
import csv
import sys


def load_rows(path):
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().rstrip("\n").split("\n")
    sep = "\t" if "\t" in lines[0] else ","
    hdr = [h.strip() for h in lines[0].split(sep)]
    rows = []
    for line in lines[1:]:
        if not line:
            continue
        r = line.split(sep)
        if len(r) < len(hdr):
            r += [""] * (len(hdr) - len(r))
        d = dict(zip(hdr, [x.strip() for x in r]))
        if not d.get("token"):
            continue
        try:
            f = float(d.get("freq") or 0)
        except ValueError:
            f = 0.0
        rows.append({"token": d["token"], "gloss": d.get("gloss", ""),
                     "lang": d.get("lang", ""), "freq": f})
    return rows


def assign_codes(rows, n_codes=64):
    """按共享义键分簇 -> 簇按总频降序 -> 均分到 64 个卦码。"""
    groups = {}
    for r in rows:
        key = (r["gloss"] or "").strip() or ("\x00" + r["token"][:2])
        g = groups.setdefault(key, {"freq": 0.0, "members": []})
        g["freq"] += r["freq"]
        g["members"].append(r)
    order = sorted(groups.values(), key=lambda g: -g["freq"])
    # 每簇分到 64 个码之一；簇数 > 64 时按总频轮转分配（保持同义键仍同码）
    for gi, g in enumerate(order):
        code = gi % n_codes
        g["code"] = code
        for mi, r in enumerate(sorted(g["members"], key=lambda x: -x["freq"])):
            r["addr"] = format(code, "06b")
            r["zi"] = "%s-%d" % (r["addr"], mi)
    # sun：频率档（对数分档，最多 8 档）
    freqs = sorted({r["freq"] for r in rows}, reverse=True)
    bands = {}
    for i, f in enumerate(freqs):
        bands[f] = min(7, int(i * 8 / max(1, len(freqs))))
    for r in rows:
        r["band"] = bands[r["freq"]]
        r["sun"] = "%s-%d" % (r["zi"], r["band"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="词频表（TSV/CSV）")
    ap.add_argument("--out", required=True, help="输出 vocab CSV")
    args = ap.parse_args()

    rows = load_rows(args.inp)
    if not rows:
        raise SystemExit("输入为空: %s" % args.inp)
    assign_codes(rows)
    cols = ["id", "token", "lang", "freq", "tier", "addr", "gua_up", "gua_dn", "zi", "sun"]
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
        w.writerow(cols)
        for i, r in enumerate(sorted(rows, key=lambda x: -x["freq"]), start=1):
            a = r["addr"]
            w.writerow([i, r["token"], r["lang"], "%g" % r["freq"],
                        r["band"], a, a[:3], a[3:], r["zi"], r["sun"]])
    print("wrote %d tokens -> %s" % (len(rows), args.out), flush=True)


if __name__ == "__main__":
    main()
