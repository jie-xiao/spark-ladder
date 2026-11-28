# -*- coding: utf-8 -*-
import torch

from spark_ladder.masks import build_masks
from spark_ladder.model import SparkLM, count_params


def test_masks_row_dependent():
    import numpy as np
    is_zh = np.asarray([[True] * 16, [False] * 16], dtype=bool)   # (B, T)
    dense, wide = build_masks(is_zh, T=16, dense_w=4, wide_w=8, stride=2)
    assert dense.shape == (1, 1, 16, 16)
    # 中文行: 距离 4 的奇数位置可见（stride=2 且 < wide_w）
    assert wide[0, 0, 4, 0] is True or bool(wide[0, 0, 4, 0]) is True
    # 英文行: 中窗内稠密
    assert bool(wide[0, 0, 6, 0]) is True


def test_tiny_forward_and_gua():
    import numpy as np
    model = SparkLM(vocab=32, dim=32, layers=2, heads=4, kv_heads=2,
                    cells=(4, 8, 8), gua_dyn=True,
                    log_prior=np.zeros(64, dtype=np.float32), gua_cell_map=[0, 1, 2, 3])
    ids = torch.randint(0, 32, (1, 12))
    addr = torch.randint(0, 4, (1, 12))
    zi = torch.randint(0, 8, (1, 12))
    sun = torch.randint(0, 8, (1, 12))
    zh = torch.zeros(1, 12, dtype=torch.bool)
    out = model(ids, addr, zi, sun, zh)
    assert out.shape == (1, 12, 32)
    assert torch.isfinite(out).all()
    assert count_params(model) > 0
