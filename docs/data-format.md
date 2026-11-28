# 数据格式

## 1. 词表 `vocab/vocab_64k.csv`

制表符分隔，必需列（顺序任意）：

| 列 | 说明 | 示例 |
|---|---|---|
| `id` | 递增 id；追加式协议，已有 id 永不改 | `1` |
| `token` | 词/字/符号 | `的` |
| `lang` | `zh` / `en` / `code`；`zh` 行使用宽窗 | `zh` |
| `freq` | 语料频次（用作先验与排序） | `4738579` |
| `addr` | 6 bit 卦码 | `000100` |
| `zi` | 可互换集 | `000100-26` |
| `sun` | 注意力层级带 | `000100-26-1` |

可选列：`tier`、`pos`、`domain`、`align`、`gloss`、`gua_up`、`gua_dn`、`macro`。
`gua_up`/`gua_dn` = `addr` 的高 3 位 / 低 3 位。

构建方式（参考实现）：

```bash
python -m spark_ladder.build_vocab --in wordlist.tsv --out vocab/vocab_64k.csv
```

输入只需 `token` 与 `freq`，有 `gloss` 时按共享义键聚类（跨语言同义键同簇），
无 `gloss` 时按字符二元组聚类。

## 2. 语料 `datasets/text/*.txt`

纯文本，UTF-8。预训练时每个文件编码为 `tokcache/<name>.txt.bin`
（uint32 token 序列）。`--bin-weights` 用文件名关键字匹配采样权重。

## 3. SFT 数据 `*.jsonl`

一行一条对话，`messages` 数组，role ∈ system/user/assistant：

```json
{"messages":[
  {"role":"user","content":"为什么旧书店很难赚钱？"},
  {"role":"assistant","content":"旧书店的利润薄，主要靠两头……"}
]}
```

训练只在 assistant 正文 + 最后一个 `<|end|>` 上算损失。
多轮对话拼接时中间 assistant 轮不带 `<|end|>`（模板约定）。

## 4. 评测数据

与 SFT 同格式。掩码 PPL 与训练口径一致（只算 assistant 跨度）。

## 5. 教师蒸馏输入

- 思辨模式：内置 45 个话题 x 7 个角度，也可 `--topics`/`--angles` 覆盖。
- 知识模式：`--facts` 文件，一行一条事实/问题，例如：

```
为什么海水是咸的
什么是通货膨胀
```
