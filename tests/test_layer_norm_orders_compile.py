"""Per-molecule layer_norm_orders must honour changing segment boundaries under torch.compile."""

import pytest
import torch

from equiv_dens.nn.modules.network_blocks import layer_norm_orders

D = 1 + 3 + 5
# Use aot_eager on CPU where Inductor C++ codegen fails on index_add scatter.
BACKEND = "inductor" if torch.cuda.is_available() else "aot_eager"


def _batch(sizes, seed):
    g = torch.Generator().manual_seed(seed)
    parts = [torch.randn(1, n, D, 6, generator=g) * (k + 1) + k for k, n in enumerate(sizes)]
    idx = torch.cat([torch.full((n,), k, dtype=torch.long) for k, n in enumerate(sizes)])
    return torch.cat(parts, dim=1), (idx, len(sizes)), parts


def _eager(parts):
    return torch.cat([layer_norm_orders(p) for p in parts], dim=1)


@pytest.mark.parametrize("dynamic", [True, False])
def test_compiled_layer_norm_orders_tracks_segments(dynamic):
    compiled = torch.compile(layer_norm_orders, dynamic=dynamic, backend=BACKEND)
    # same total atom count, different molecule boundaries, then a different count
    for sizes, seed in (([5, 7], 0), ([4, 8], 1), ([3, 3, 6], 2), ([9], 3)):
        x, seg, parts = _batch(sizes, seed)
        got = compiled(x, seg)
        assert torch.allclose(got, _eager(parts), atol=1e-4), f"segments {sizes} not honoured under compile"


def test_compiled_pooled_without_segments():
    compiled = torch.compile(layer_norm_orders, dynamic=True, backend=BACKEND)
    x, _, _ = _batch([5, 7], 0)
    assert torch.allclose(compiled(x), layer_norm_orders(x), atol=1e-5)
