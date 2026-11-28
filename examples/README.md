# 示例数据

| 文件 | 用途 |
|---|---|
| `corpus_demo.txt` | 预训练语料样例（中英混排） |
| `wordlist_demo.tsv` | 词表构建输入（token/gloss/lang/freq） |
| `vocab_demo.csv` | 由 wordlist 构建出的词表（`build_vocab.py` 产物） |
| `sft_demo.jsonl` | SFT 训练样例（user/assistant 两轮 + 多轮） |
| `eval_demo.jsonl` | 掩码 PPL 评测样例 |
| `facts_demo.txt` | 教师蒸馏·知识模式的事实清单 |

## 最小可跑流程

```bash
# 1) 词表（示例已生成，可跳过）
python -m spark_ladder.build_vocab --in examples/wordlist_demo.tsv --out examples/vocab_demo.csv

# 2) 预训练小模型（几步即可验证管线）
mkdir -p /tmp/demo/{vocab,datasets/text}
cp examples/vocab_demo.csv /tmp/demo/vocab/vocab_64k.csv
cp examples/corpus_demo.txt /tmp/demo/datasets/text/
python -m spark_ladder.pretrain --root /tmp/demo --dim 64 --layers 2 --heads 4 \
  --kv-heads 2 --seq 32 --bs 1 --accum 1 --steps 3 --gua-dynamics

# 3) SFT
python -m spark_ladder.sft --root /tmp/demo --base-ckpt /tmp/demo/ckpt/best.pt \
  --data-files examples/sft_demo.jsonl --eval-data examples/eval_demo.jsonl \
  --dim 64 --layers 2 --heads 4 --kv 2 --seq 256 --steps 4 --accum 1 --cpu --gua --eval-every 2

# 4) 评测 + 续写探针
python -m spark_ladder.evaluate --ckpt /tmp/demo/sft_ckpt/best.pt \
  --vocab examples/vocab_demo.csv --eval-data examples/eval_demo.jsonl \
  --prompt "秋天的风从街道尽头吹过来，" --n-tokens 20

# 5) 对话
python -m spark_ladder.chat --ckpt /tmp/demo/sft_ckpt/best.pt \
  --vocab examples/vocab_demo.csv --max-new 20
```

> 示例模型只有 0.1M 参数、训练几步，输出是乱码——这是刻意的，
> 用来验证管线而不是验证效果。
