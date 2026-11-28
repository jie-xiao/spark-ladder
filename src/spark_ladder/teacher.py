# -*- coding: utf-8 -*-
"""教师蒸馏数据生成：用更强的老师模型批量产出多轮中文 SFT 数据。

两种模式：
  socratic  思辨对话：种子题（话题 x 角度）→ 答 → 追问 → 答 …… 共 N 轮
  knowledge 知识对话：锚定事实 → 自然语言讲透 → 一轮追问 → 答（1~2 轮）

老师接口：任何 OpenAI 兼容 /v1/chat/completions。
凭据只走环境变量（不写进代码，避免泄漏）：
  SPARK_TEACHER_BASE_URL   默认 http://127.0.0.1:30000/v1
  SPARK_TEACHER_API_KEY    必填
  SPARK_TEACHER_MODEL      必填，如 qwen3.8-27b

过滤（全部可复现、不依赖人工）：
  - 电商客服腔（"亲/发货/订单…"）
  - 英文单词泄漏（口语外来词放行白名单）
  - 编号列表格式（"1. / 第一，…"）—— 训练目标是不用编号的自述体
  - 空指代（"它/这/那"开头且短文）
  - 三字/二字重复（c3>=4 次、二字占比超阈值）
  - 追问与回答的大二元组重复（回声检测）
"""
import argparse
import hashlib
import json
import os
import re
import time
import urllib.request

ECOM = re.compile(r"亲，|亲亲|发货|订单|退款|签收|快递|宝贝|拍下|优惠券|售后|客服")
LATIN = re.compile(r"[A-Za-z]{4,}")
LATIN_WHITELIST = {"deadline", "banner", "coffee", "emoji", "holiday", "birthday",
                   "weekend", "channel", "platform", "strategy", "portfolio",
                   "option", "coupon", "salary", "bonus", "vacation", "meeting",
                   "feedback", "network", "content", "design", "product", "brand",
                   "model", "system", "logic", "habit", "moment"}
CJK = re.compile(r"[\u4e00-\u9fff]")
LIST_PAT = re.compile(r"^\s*1[.、）\)]|^\s*第一[，。：]")

ASSIST_SYS = ("你是一位有独立思考习惯的人，在和朋友深入探讨一个观念。"
              "回答要有明确判断和一两个具体理由或例子，语言克制口语但不啰嗦，"
              "不用编号列表，不堆套话、不客服腔，80到280字。")
USER_SYS = ("你是对话中的另一方。根据对方刚说的内容，提一个更尖锐、更具体的追问，"
            "让他不得不给出实质回答。只输出追问本身，一两句，不超过40字，"
            "不复述对方的话，不解释为什么问。")
KNOW_SYS = ("你是一位讲得清楚的老师。用自然的口语把一个问题讲透："
            "先给结论，再给两三个关键原因或例子，必要时区分易混概念。"
            "不用编号列表，不堆术语，120到350字。")


def cjk_ratio(s):
    return len(CJK.findall(s)) / len(s) if s else 0.0


def rep_check(t, kind):
    """三字/二字重复检测；返回 [(原因:数值)]。"""
    from collections import Counter
    cjk = lambda ch: bool(CJK.match(ch))
    out = []
    c3 = [t[i:i + 3] for i in range(len(t) - 2) if all(cjk(c) for c in t[i:i + 3])]
    if c3:
        top = Counter(c3).most_common(1)[0]
        if top[1] >= 4:
            out.append("c3=%d" % top[1])
    b = [t[i:i + 2] for i in range(len(t) - 1) if all(cjk(c) for c in t[i:i + 2])]
    if b:
        topb = Counter(b).most_common(1)[0]
        limit = 0.30 if kind == "u" else 0.25
        if topb[1] / len(b) > limit:
            out.append("b=%.2f" % (topb[1] / len(b)))
    return out


def bigram_set(t):
    cjk = lambda ch: bool(CJK.match(ch))
    return {t[i:i + 2] for i in range(len(t) - 1) if all(cjk(c) for c in t[i:i + 2])}


def echo_ok(cur, prev, kind):
    cb, pb = bigram_set(cur), bigram_set(prev)
    if not cb or not pb:
        return True, 0.0
    ov = len(cb & pb) / len(cb)
    limit = 0.5 if kind == "u" else 0.6
    return ov <= limit, ov


def empty_ref(t):
    return len(t) < 120 and bool(re.search(r"^(它|这|那|该|此)[个种些位条]", t[:15]))


def ok_user(t, min_len=8, max_len=180):
    t = t.strip()
    r = []
    if not (min_len <= len(t) <= max_len):
        r.append("len=%d" % len(t))
    if cjk_ratio(t) < 0.4:
        r.append("cjk=%.2f" % cjk_ratio(t))
    if ECOM.search(t):
        r.append("ecom=%s" % ECOM.search(t).group())
    for m in LATIN.finditer(t):
        if m.group().lower() not in LATIN_WHITELIST:
            r.append("latin=%s" % m.group())
    r += rep_check(t, "u")
    return (not r), r


def ok_assistant(t, prev_user, max_len=700):
    t = t.strip()
    r = []
    if not (80 <= len(t) <= max_len):
        r.append("len=%d" % len(t))
    if cjk_ratio(t) < 0.45:
        r.append("cjk=%.2f" % cjk_ratio(t))
    if ECOM.search(t):
        r.append("ecom=%s" % ECOM.search(t).group())
    for m in LATIN.finditer(t):
        if m.group().lower() not in LATIN_WHITELIST:
            r.append("latin=%s" % m.group())
    if LIST_PAT.search(t):
        r.append("list_fmt")
    if empty_ref(t):
        r.append("empty_ref")
    r += rep_check(t, "a")
    eok, ov = echo_ok(t, prev_user, "a")
    if not eok:
        r.append("echo=%.2f" % ov)
    return (not r), r


class Teacher:
    def __init__(self, base_url=None, api_key=None, model=None, timeout=180):
        self.base_url = (base_url or os.environ.get("SPARK_TEACHER_BASE_URL")
                         or "http://127.0.0.1:30000/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("SPARK_TEACHER_API_KEY", "")
        self.model = model or os.environ.get("SPARK_TEACHER_MODEL", "")
        self.timeout = timeout
        if not self.api_key:
            raise SystemExit("需要环境变量 SPARK_TEACHER_API_KEY（老师接口的 key）")
        if not self.model:
            raise SystemExit("需要环境变量 SPARK_TEACHER_MODEL（老师模型名）")

    def chat(self, messages, max_tokens=1200, temperature=0.9):
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": "Bearer " + self.api_key,
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            d = json.loads(r.read())
        return (d["choices"][0]["message"].get("content") or "").strip()

    # -- 单条对话：思辨 --
    def socratic(self, topic, angle, n_turns=2, retry=3):
        msgs = [{"role": "user", "content": "%s：%s" % (topic, angle)}]
        for turn in range(n_turns + 1):
            a = ""
            for _ in range(retry):
                try:
                    cand = self.chat([{"role": "system", "content": ASSIST_SYS}] + msgs,
                                     max_tokens=1200, temperature=0.9)
                except Exception:
                    continue
                ok, _ = ok_assistant(cand, msgs[-1]["content"])
                if ok:
                    a = cand
                    break
            if not a:
                return None
            msgs.append({"role": "assistant", "content": a})
            if turn < n_turns:
                u = ""
                for _ in range(retry):
                    try:
                        cand = self.chat([{"role": "system", "content": USER_SYS},
                                          {"role": "user",
                                           "content": "对方刚说了：\n%s\n请追问。" % a}],
                                         max_tokens=800, temperature=0.95)
                    except Exception:
                        continue
                    ok, reasons = ok_user(cand)
                    eok, ov = echo_ok(cand, a, "u")
                    if ok and eok:
                        u = cand
                        break
                if not u:
                    return None
                msgs.append({"role": "user", "content": u})
        users = [m["content"] for m in msgs if m["role"] == "user"]
        if len(set(users)) != len(users) or msgs[-1]["role"] != "assistant":
            return None
        return {"messages": msgs}

    # -- 单条对话：知识 --
    def knowledge(self, fact, n_turns=1, retry=3):
        q = fact.strip()
        if not q.endswith(("？", "?")):
            q = "想弄明白一件事：" + q.rstrip("。") + "？"
        msgs = [{"role": "user", "content": q}]
        for turn in range(n_turns + 1):
            a = ""
            for _ in range(retry):
                try:
                    cand = self.chat([{"role": "system", "content": KNOW_SYS}] + msgs,
                                     max_tokens=1200, temperature=0.8)
                except Exception:
                    continue
                ok, _ = ok_assistant(cand, msgs[-1]["content"], max_len=800)
                if ok:
                    a = cand
                    break
            if not a:
                return None
            msgs.append({"role": "assistant", "content": a})
            if turn < n_turns:
                u = ""
                for _ in range(retry):
                    try:
                        cand = self.chat([{"role": "system", "content": USER_SYS},
                                          {"role": "user",
                                           "content": "对方刚说了：\n%s\n请追问。" % a}],
                                         max_tokens=800, temperature=0.95)
                    except Exception:
                        continue
                    ok, _ = ok_user(cand)
                    if ok:
                        u = cand
                        break
                if not u:
                    return None
                msgs.append({"role": "user", "content": u})
        if msgs[-1]["role"] != "assistant":
            return None
        return {"messages": msgs}


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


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
    ap.add_argument("--mode", choices=["socratic", "knowledge"], default="socratic")
    ap.add_argument("--topics", default="", help="逗号分隔话题；空则用内置列表")
    ap.add_argument("--angles", default="", help="逗号分隔角度；空则用内置列表")
    ap.add_argument("--facts", default="", help="知识模式：facts 文件（一行一条）")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.set_defaults(**preset)
    args = ap.parse_args()

    topics = [t.strip() for t in args.topics.split(",") if t.strip()] or [
        "自由意志", "道德相对主义", "电车难题", "存在主义", "认识论", "正义与公平",
        "幸福", "死亡", "语言与思想", "孤独", "选择与代价", "传统与变革",
        "个人与社会", "权力与制度", "信任", "理性与情感", "审美与美", "教育与成长",
        "公平分配", "人性本善或本恶", "因果与责任", "意义与虚无", "自由与规则",
        "记忆与身份", "命运与偶然", "孤独与连接", "欲望与节制", "时间感知", "真理与信念",
        "自我与他者", "责任与边界", "妥协与坚持", "勇气", "谦卑", "尊严",
        "沉默与表达", "诚实与善意的谎言", "利己与利他", "短期快乐与长期价值",
        "确定性与风险", "控制与放手", "比较与参照", "内卷与躺平", "成功与意义",
        "责任与自由", "算法与直觉", "隐私与便利", "效率与公平", "传统智慧与现代科学"]
    angles = [a.strip() for a in args.angles.split(",") if a.strip()] or [
        "你怎么看这件事，说出一个不常见的角度",
        "反方最有力的观点是什么，你怎么回应",
        "举一个真实的生活例子来说明它",
        "它和另一件看似无关的事有什么深层联系",
        "如果走到极端会发生什么",
        "古今中外的哲学家或思想家对它的看法有什么分歧",
        "普通人理解它时最容易犯的错误是什么"]

    teacher = Teacher()
    seen = set()
    if os.path.isfile(args.out):
        for l in open(args.out, encoding="utf-8"):
            try:
                m = json.loads(l)["messages"]
                seen.add(md5(m[0]["content"][:80]))
            except Exception:
                pass

    if args.mode == "knowledge":
        if not args.facts or not os.path.isfile(args.facts):
            raise SystemExit("knowledge 模式需要 --facts <文件>，一行一条事实")
        facts = [l.strip() for l in open(args.facts, encoding="utf-8") if l.strip()]
    else:
        facts = ["%s|%s" % (topics[i % len(topics)], angles[(i * 7) % len(angles)])
                 for i in range(max(args.n * 4, 200))]

    kept, attempt, t0 = 0, 0, time.time()
    mode = "a" if os.path.isfile(args.out) else "w"
    import random
    rng = random.Random(args.seed)
    order = list(range(len(facts)))
    rng.shuffle(order)
    with open(args.out, mode, encoding="utf-8") as out:
        while kept < args.n and attempt < len(order):
            item = facts[order[attempt]]
            attempt += 1
            if args.mode == "knowledge":
                d = teacher.knowledge(item, n_turns=args.turns)
            else:
                topic, angle = item.split("|", 1)
                d = teacher.socratic(topic, angle, n_turns=args.turns)
            if d is None:
                continue
            key = md5(d["messages"][0]["content"][:80])
            if key in seen:
                continue
            seen.add(key)
            out.write(json.dumps(d, ensure_ascii=False) + "\n")
            out.flush()
            kept += 1
            if kept % 10 == 0:
                el = time.time() - t0
                print("[teacher %s] %d/%d attempts=%d %.0fs (%.1f/min)"
                      % (args.mode, kept, args.n, attempt, el, kept / el * 60 if el else 0),
                      flush=True)
    print("[teacher %s] DONE %d dialogues, %.0fs" % (args.mode, kept, time.time() - t0),
          flush=True)


if __name__ == "__main__":
    main()
