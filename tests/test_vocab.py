# -*- coding: utf-8 -*-
import numpy as np

from spark_ladder.vocab import encode_text, ladder_arrays, load_vocab


def test_load_and_ladder(tmp_path):
    p = tmp_path / "v.csv"
    p.write_text("id\ttoken\tlang\tfreq\taddr\tzi\tsun\n"
                 "1\t的\tzh\t10\t000000\t000000-0\t000000-0-0\n"
                 "2\tthe\ten\t9\t000001\t000001-0\t000001-0-0\n", encoding="utf-8")
    tokens, ids, cols = load_vocab(str(p))
    assert tokens[0] == "的" and "the" in ids
    lad = ladder_arrays(cols)
    assert lad["cells"][0] == 2 + 1  # 两个 addr + 特殊符空串
    assert lad["zh"][0] is np.True_ or bool(lad["zh"][0]) is True
    assert len(lad["addr"]) == len(tokens)


def test_encode_text_longest_match(tmp_path):
    p = tmp_path / "v.csv"
    p.write_text("id\ttoken\tlang\tfreq\taddr\tzi\tsun\n"
                 "1\t书\tzh\t5\t000000\t0\t0\n"
                 "2\t书店\tzh\t3\t000001\t0\t0\n", encoding="utf-8")
    tokens, ids, _ = load_vocab(str(p))
    out = encode_text("书店", ids)
    assert out == [ids["书店"]], out
    # 未登录字符 -> <unk>
    assert encode_text("猫", ids) == [ids["<unk>"]]
