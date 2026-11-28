# -*- coding: utf-8 -*-
import numpy as np
import torch

from spark_ladder.gua import GuaState, build_change_adjacency, change_mask


def test_adjacency_degree():
    a = build_change_adjacency(64)
    assert a.shape == (64, 64)
    assert (a.sum(axis=1) == 7).all()
    assert (a == a.T).all()


def test_forward_matches_loop():
    torch.manual_seed(0)
    gs = GuaState(dim=64, layers=2, dh=16)
    gua = torch.zeros(1, 48, dtype=torch.long)
    gua[0, 10] = 7
    gua[0, 20] = 21
    f1, s1, a1 = gs(gua)
    f2, s2, a2 = gs.forward_loop(gua)
    assert torch.allclose(f1, f2, atol=1e-4), (f1 - f2).abs().max()
    assert torch.allclose(s1, s2, atol=1e-4)


def test_entropy_and_change_mask():
    gs = GuaState(dim=64, layers=2, dh=16)
    gua = torch.zeros(1, 32, dtype=torch.long)
    gua[0, 5] = 3
    fast, slow, _ = gs(gua)
    for x in (fast, slow):
        e = -(x.clamp_min(1e-12) * x.clamp_min(1e-12).log()).sum(-1)
        assert e.min() > -1e-4 and e.max() <= np.log(64) + 1e-3
    ch = change_mask(gua)
    assert ch[0, 0].item() == 0.0
    assert ch[0, 5].item() == 1.0 and ch[0, 6].item() == 1.0
