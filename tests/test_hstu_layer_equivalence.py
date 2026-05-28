"""L1 bit-equivalence test: STULayer vs STULayerRef.

Both implementations share the same nn.Parameter shapes, so weights can be
copied between them. A discrepancy proves a bug in one or the other; matching
proves the math is correct.

Run: pytest tests/test_hstu_layer_equivalence.py -xvs
"""
from __future__ import annotations

import torch

from primus_dlrm.config import HSTUConfig
from primus_dlrm.models.hstu import STULayer
from primus_dlrm.models.hstu.position_encoder import (
    RelativeBucketedTimeAndPositionBasedBias,
)
from primus_dlrm.models.hstu._canonical_ref import RelativeBiasRef, STULayerRef


def _seed(s: int = 0):
    torch.manual_seed(s)


def _copy_layer_weights(src: STULayer, dst: STULayerRef) -> None:
    with torch.no_grad():
        dst._uvqk.weight.copy_(src._uvqk.weight)
        dst._uvqk.bias.copy_(src._uvqk.bias)
        dst._o.weight.copy_(src._o.weight)
        dst._o.bias.copy_(src._o.bias)
        dst._norm_input.weight.copy_(src._norm_input.weight)
        dst._norm_input.bias.copy_(src._norm_input.bias)
        dst._norm_attn.weight.copy_(src._norm_attn.weight)
        dst._norm_attn.bias.copy_(src._norm_attn.bias)


def test_stulayer_forward_matches_ref():
    _seed(0)
    hc = HSTUConfig(
        d_model=16, num_heads=2, attention_dim=8, hidden_dim=8,
        n_layers=1, dropout=0.0, layer_norm_eps=1e-6, init_std=0.02,
        max_seq_len=12, use_relative_time_pos_bias=False,
    )
    B, N = 2, 6

    layer = STULayer(hc).eval()
    ref = STULayerRef(
        d_model=hc.d_model, num_heads=hc.num_heads,
        attention_dim=hc.attention_dim, hidden_dim=hc.hidden_dim,
        dropout=0.0, layer_norm_eps=hc.layer_norm_eps,
    ).eval()
    _copy_layer_weights(layer, ref)

    x = torch.randn(B, N, hc.d_model, dtype=torch.float32)
    # Vary per-user real lengths to exercise the validity mask.
    valid_mask = torch.tensor(
        [[True] * 4 + [False] * 2,
         [True] * 6],
        dtype=torch.bool,
    )

    out = layer(x, valid_mask)
    out_ref = ref(x, valid_mask)

    assert torch.allclose(out, out_ref, atol=1e-6, rtol=1e-5), (
        out - out_ref).abs().max().item()


def test_stulayer_backward_matches_ref():
    _seed(1)
    hc = HSTUConfig(
        d_model=12, num_heads=2, attention_dim=6, hidden_dim=6,
        n_layers=1, dropout=0.0, layer_norm_eps=1e-6, init_std=0.02,
        max_seq_len=8, use_relative_time_pos_bias=False,
    )
    B, N = 2, 5

    layer = STULayer(hc).train()
    ref = STULayerRef(
        d_model=hc.d_model, num_heads=hc.num_heads,
        attention_dim=hc.attention_dim, hidden_dim=hc.hidden_dim,
        dropout=0.0, layer_norm_eps=hc.layer_norm_eps,
    ).train()
    _copy_layer_weights(layer, ref)

    x1 = torch.randn(B, N, hc.d_model, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    valid_mask = torch.ones(B, N, dtype=torch.bool)

    out1 = layer(x1, valid_mask)
    out2 = ref(x2, valid_mask)
    out1.sum().backward()
    out2.sum().backward()

    assert torch.allclose(x1.grad, x2.grad, atol=1e-6, rtol=1e-5), (
        x1.grad - x2.grad).abs().max().item()
    assert torch.allclose(
        layer._uvqk.weight.grad, ref._uvqk.weight.grad, atol=1e-6, rtol=1e-5,
    )
    assert torch.allclose(
        layer._o.weight.grad, ref._o.weight.grad, atol=1e-6, rtol=1e-5,
    )


def test_stulayer_with_relative_bias_matches_ref():
    _seed(2)
    hc = HSTUConfig(
        d_model=16, num_heads=2, attention_dim=8, hidden_dim=8,
        n_layers=1, dropout=0.0, layer_norm_eps=1e-6, init_std=0.02,
        max_seq_len=10, num_time_buckets=32, use_relative_time_pos_bias=True,
    )
    B, N = 2, 6

    layer = STULayer(hc).eval()
    ref = STULayerRef(
        d_model=hc.d_model, num_heads=hc.num_heads,
        attention_dim=hc.attention_dim, hidden_dim=hc.hidden_dim,
        dropout=0.0, layer_norm_eps=hc.layer_norm_eps,
    ).eval()
    _copy_layer_weights(layer, ref)

    bias = RelativeBucketedTimeAndPositionBasedBias(
        max_seq_len=hc.max_seq_len, num_buckets=hc.num_time_buckets,
    ).eval()
    bias_ref = RelativeBiasRef(
        max_seq_len=hc.max_seq_len, num_buckets=hc.num_time_buckets,
    ).eval()
    with torch.no_grad():
        bias_ref._ts_w.copy_(bias._ts_w)
        bias_ref._pos_w.copy_(bias._pos_w)

    x = torch.randn(B, N, hc.d_model, dtype=torch.float32)
    timestamps = torch.tensor(
        [[1, 2, 5, 11, 100, 1000],
         [1, 1, 1, 2, 4, 8]], dtype=torch.float32,
    )
    valid_mask = torch.ones(B, N, dtype=torch.bool)

    rel_b = bias(timestamps)
    rel_b_ref = bias_ref(timestamps)
    assert torch.allclose(rel_b, rel_b_ref, atol=1e-6, rtol=1e-5)

    # Same relative-bias tensor broadcast across batch in fast impl; ref test
    # exercises the per-batch path via the [B, N, N] slice.
    out = layer(x, valid_mask, relative_bias=rel_b)
    # For the ref, pass [N, N] of batch 0 — ref is per-batch in the loop,
    # whereas fast impl broadcasts [B, N, N] via unsqueeze(1). Verify both
    # batches separately.
    for b in range(B):
        out_ref = ref(
            x[b : b + 1], valid_mask[b : b + 1],
            relative_bias=rel_b_ref[b : b + 1],
        )
        assert torch.allclose(out[b : b + 1], out_ref, atol=1e-6, rtol=1e-5)
