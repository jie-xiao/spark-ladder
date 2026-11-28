# Spark Ladder · 阶梯先验中文语言模型

> ⚠️ **教育用途声明 · Educational Use Only**
>
> 本项目仅供**学习、教学与非商业研究**。**任何商业用途——包括云服务/API 售卖、
> 商业产品内嵌、企业内部生产使用、付费课程或付费咨询——都必须先取得著作权人的书面授权。**
> 许可证为 AGPL-3.0 + Commons Clause（禁止出售、强制开源，网络服务同样适用）；
> 详见 [`LICENSE`](LICENSE)、[`ADDITIONAL_TERMS.md`](ADDITIONAL_TERMS.md)、[`NOTICE.md`](NOTICE.md)。

用《周易》的层级结构（8 卦 → 64 卦 → 4096 交互）给词表建立**离散层级先验**，
再用 fast/slow 双卦状态机建模"话题处于哪一卦、何时换卦"，
在一个 891M 参数的中文模型上完成"预训练 → 对话微调 → 教师蒸馏"的完整流水线。

> 这不是玄学模型：卦码是确定性的层级聚类键（同义键 → 同簇 → 同卦码），
> 作用是让"语义相近的词从第一步就落在同一个格子"。
> 所有先验都可在消融里关掉（`--no-ladder` / 不加 `--gua-dynamics`）。

---

## 特性

- **阶梯先验**：addr（6 bit 卦码）/ zi（可互换集）/ sun（注意力层级带）三级加性查表
  + addr 关系偏置 + 词向量按阶梯质心初始化
- **语言无关的窗口先验**：一半头稠密近端，一半头分段跨远；中文行宽窗、英文行中窗
- **卦动力学**：变爻图上的 fast/slow 双状态机，特征分解 + FFT 因果卷积，
  O(T) 串行 HMM 变成批量算子；变化点发射辅助损失
- **两阶段训练**：预训练（三组学习率 + P 控制器 + 平台期早停）→ SFT（追加对话词表、
  assistant 掩码损失、角色 token 屏蔽）
- **教师蒸馏**：任意 OpenAI 兼容接口的老师模型批量生成思辨/知识对话，
  带客服腔/英文泄漏/编号列表/空指代/重复/回声六类确定性过滤
- **续写探针**：专治"SFT 改善风格但悄悄弄坏基础续写"的退化（见下文）
- 纯 PyTorch + NumPy，CPU 可跑通全流程

## 架构

```
                     ┌──────────── 词表阶梯 ────────────┐
 token ──> addr(64卦) ──> zi(可互换集) ──> sun(注意力带)
   │           │                │                │
   ├─ tok.weight ──┐            │                │
   │   (阶梯质心)   ├─ 加性叠加 ─> x = 1.0·tok + 0.35·a + 0.20·z + 0.10·s
   ├─ a_tbl ───────┤
   ├─ z_tbl ───────┤
   └─ s_tbl ───────┘
                                │
        ┌───────────────────────┴────────────────────────┐
        │  LadderAttention：Q += rel[addr]                │
        │  前半头稠密窗口(dist<512) / 后半头分段宽窗(<4096) │
        │  中文行=宽窗，英文行=中窗(1024)                  │
        └───────────────────────┬────────────────────────┘
                                │
        ┌───────────────────────┴────────────────────────┐
        │  GuaState（可选）：f_{t+1}=.9f+.1Pf+emit·onehot  │
        │                   g_{t+1}=.995g+.005Pg+κ(f-g)   │
        │  fast -> 输入注入；slow -> 每层 Q 偏置 + 变化点发射 │
        └─────────────────────────────────────────────────┘
```

## 目录结构

```
.
├── README.md
├── LICENSE                       # MIT
├── pyproject.toml                # 可 pip install -e .
├── requirements.txt
├── configs/
│   ├── pretrain.yaml             # 预训练参数预设（891M 实测）
│   ├── sft.yaml                  # SFT 参数预设
│   └── teacher.yaml              # 教师蒸馏预设
├── scripts/                      # 一行入口（封装 python -m）
│   ├── pretrain.sh
│   ├── sft.sh
│   ├── gen_socratic.sh
│   ├── eval.sh
│   └── chat.sh
├── src/spark_ladder/
│   ├── vocab.py                  # 词表加载 / 阶梯数组 / 贪心编码
│   ├── build_vocab.py            # 参考词表构建（共享义键 -> 卦码）
│   ├── init.py                   # 阶梯质心初始化
│   ├── masks.py                  # 行相关因果掩码
│   ├── gua.py                    # 卦动力学（双状态机 + 特征分解 + FFT）
│   ├── model.py                  # SparkLM
│   ├── data.py                   # 语料打包 / SFT 掩码打包
│   ├── pretrain.py               # 预训练
│   ├── sft.py                    # SFT
│   ├── teacher.py                # 教师蒸馏数据生成
│   ├── evaluate.py               # 掩码 PPL + 裸续写探针
│   └── chat.py                   # 对话 REPL
├── examples/                     # 最小可跑数据
├── docs/
│   ├── architecture.md           # 架构与公式
│   ├── data-format.md            # 数据格式
│   └── training.md               # 训练方法、实测、已知局限
└── tests/                        # 单元测试（pytest）
```

## 快速开始

### 1. 安装

```bash
git clone <repo-url> spark-ladder && cd spark-ladder
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"        # 或 pip install -r requirements.txt
export PYTHONPATH=$PWD/src     # 未 pip install 时需要
```

> 若遇到 `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x`，
> 说明本机 torch 是针对 NumPy 1.x 编译的，装 `pip install "numpy<2"` 即可。

### 2. 准备词表与语料

```bash
mkdir -p vocab datasets/text
python -m spark_ladder.build_vocab --in examples/wordlist_demo.tsv --out vocab/vocab_64k.csv
cp your_corpus_*.txt datasets/text/
```

### 3. 预训练

```bash
python -m spark_ladder.pretrain --config configs/pretrain.yaml --root .
# 产物：ckpt/best.pt（全局最小 PPL）、ckpt/last.pt（可断点续训）
```

### 4. SFT

```bash
python -m spark_ladder.sft --config configs/sft.yaml --root . \
  --base-ckpt ckpt/best.pt \
  --data-files data/sft_train.jsonl --eval-data data/sft_eval.jsonl \
  --gua --mask-role
# 产物：sft_ckpt/best.pt（掩码 PPL 最小）
```

### 5. 评测与对话

```bash
# 掩码 PPL + 裸续写探针（重要：检查基础续写有没有被 SFT 破坏）
python -m spark_ladder.evaluate --ckpt sft_ckpt/best.pt --vocab vocab/vocab_64k.csv \
  --eval-data data/sft_eval.jsonl --prompt "他推开门，雨声一下子涌进来。" --n-tokens 80

# 对话 REPL
python -m spark_ladder.chat --ckpt sft_ckpt/best.pt --vocab vocab/vocab_64k.csv
```

### 6. 教师蒸馏（可选）

```bash
export SPARK_TEACHER_API_KEY=...        # 老师接口 key（不落盘）
export SPARK_TEACHER_MODEL=qwen3.8-27b
export SPARK_TEACHER_BASE_URL=http://127.0.0.1:30000/v1

python -m spark_ladder.teacher --config configs/teacher.yaml \
  --mode socratic --n 200 --out data/socratic.jsonl
python -m spark_ladder.teacher --mode knowledge --facts examples/facts_demo.txt \
  --n 50 --out data/knowledge.jsonl
```

## 数据格式

| 文件 | 格式 |
|---|---|
| 词表 | TSV：`id, token, lang, freq, addr, zi, sun`（详见 `docs/data-format.md`） |
| 语料 | `datasets/text/*.txt`，UTF-8 纯文本 |
| SFT/评测 | JSONL：`{"messages":[{"role","content"}...]}` |
| 教师事实 | 一行一条问题/事实 |

## 实测（891M，`configs/pretrain.yaml`）

| 项 | 值 |
|---|---|
| 参数量 | 891M（dim 2048 / 14 层 / 16 头 / kv 4） |
| 词表 | 128,008（预训练 128,004 + 4 个对话 token） |
| 预训练目标 PPL | 15.0（`--target-ppl`，打开先验退火） |
| SFT 数据 | 118,589 条中文对话 |
| SFT 步数 | 14,824（本次在 11,329 步暂停） |
| best 掩码 PPL | **5.62** |

## 已知局限

1. **SFT 会侵蚀裸续写能力**。SFT 数据全是对话对，没有任何裸续写监督，
   模型会"把叙事当提问"回话。`evaluate.py --prompt` 就是为此准备的探针，
   详细分析与案例见 `docs/training.md` §4。
2. **小模型有容量上限**。891M 与 27B 老师差约 30 倍，教师蒸馏转移的是
   风格与表达，不是全部知识。"全面超过老师"不成立，能做的是在
   特定维度（风格、速度、领域、个性化）超过。
3. **词表构建是参考实现**。生产环境用 CC-CEDICT/ECDICT 的义项键做聚类，
   仓库里的 `build_vocab.py` 是简化版（共享 `gloss` 键 → 卦码），
   算法结构一致，聚类质量取决于输入词表。

## 设计取舍

- **先验可退火**：阶梯组学习率可以衰减到 0（P 控制器），
  先验只在早期提供结构，不跟数据抢。
- **精确可验证**：卦状态机的向量化实现与 O(T) 串行参考实现逐元素对齐
  （`tests/test_gua.py`），不是"看起来差不多"。
- **能关掉的先验**：`--no-ladder`、`--random-init`、不加 `--gua-dynamics`
  都能回到普通 Transformer 基线，便于消融。

## 脱敏说明

本仓库由内部训练代码整理而来，发布前已做以下处理：

- 所有硬编码的绝对路径改为 `--root` / 相对路径；
- 老师接口地址、密钥、模型名改为环境变量；
- 个人/内部语料、SFT 数据、checkpoint 均未包含；
- 示例数据全部为人工构造的公开题材样例。

## 许可

**AGPL-3.0 + Commons Clause**（权限最小的源码可见许可）。

| 允许 | 禁止 |
|---|---|
| 学习、教学、科研、非营利使用 | **出售**：付费产品/付费托管/付费咨询支持/付费课程交付物 |
| 修改、再分发（须沿用同一许可） | **闭源**：分发修改版必须开源；网络服务也须开源（AGPL §13） |
| 论文/博客/课堂引用 | 移除许可与署名 |

- 许可证全文：[`LICENSE`](LICENSE)（AGPL-3.0）
- 附加上限：[`ADDITIONAL_TERMS.md`](ADDITIONAL_TERMS.md)（Commons Clause：禁止出售）
- 中文说明：[`NOTICE.md`](NOTICE.md)

> 说明：AGPL-3.0 本身是 OSI 开源许可但**允许商用**；叠加 Commons Clause 后
> 禁止商用，因此属于"源码可见"而非 OSI 开源。这是"权限最小"的取舍——
> 要纯 OSI 开源就删掉 `ADDITIONAL_TERMS.md`。
> 商业授权需另行取得著作权人书面许可。
