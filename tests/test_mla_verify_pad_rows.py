# SPDX-License-Identifier: MIT
"""A DP-padded MLA verify row gets a non-negative causal key extent.

Under DP attention a rank pads its decode step to the group's running batch (an
idle rank runs the whole step with no request). The persistent MLA plan treats
every row as `max_seqlen_q` causal queries, so a pad row with no key has a
negative causal tail; the asm kernel faulted on it (Kimi-K3 + DSpark T=4, DP16).
Host-side only: the rows the builder writes, not the kernel.
"""

from types import SimpleNamespace

import numpy as np
import pytest

aiter_mla = pytest.importorskip("atom.model_ops.attentions.aiter_mla")  # needs aiter


def _builder(*, dcp=1, sparse=False, block_size=1, rows=16):
    var = {
        name: SimpleNamespace(np=np.full(rows, -7, dtype=np.int32))
        for name in ("context_lens", "kv_indptr")
    }
    b = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    b.dcp_world_size, b.is_sparse, b.block_size = dcp, sparse, block_size
    return b, var


def test_pad_rows_of_a_verify_get_q_keys_each():
    b, var = _builder()
    # 2 real requests (12 keys in total), padded to 5 rows; q = 5.
    var["kv_indptr"].np[:3] = [0, 7, 12]
    var["context_lens"].np[:2] = [7, 5]
    assert b._pad_verify_rows_with_q_keys(var, 2, 5, 12, 5)
    assert list(var["kv_indptr"].np[:6]) == [0, 7, 12, 17, 22, 27]
    assert list(var["context_lens"].np[:5]) == [7, 5, 5, 5, 5]


def test_an_idle_rank_step_is_all_pad_rows():
    b, var = _builder()
    var["kv_indptr"].np[0] = 0
    assert b._pad_verify_rows_with_q_keys(var, 0, 3, 0, 5)
    assert list(var["kv_indptr"].np[:4]) == [0, 5, 10, 15]
    assert list(var["context_lens"].np[:3]) == [5, 5, 5]


@pytest.mark.parametrize(
    "kwargs, sched, running, q",
    [
        ({}, 4, 4, 5),  # no pad rows
        ({}, 2, 5, 1),  # plain decode: one query, no causal tail
        ({"dcp": 8}, 2, 5, 5),  # DCP verify: g_kv_indptr covers it
        ({"block_size": 16}, 2, 5, 5),  # paged layout is not planned this way
        ({"sparse": True}, 2, 5, 5),
    ],
)
def test_other_steps_leave_pad_rows_alone(kwargs, sched, running, q):
    b, var = _builder(**kwargs)
    before = {k: v.np.copy() for k, v in var.items()}
    assert not b._pad_verify_rows_with_q_keys(var, sched, running, 12, q)
    for k in var:
        assert np.array_equal(var[k].np, before[k])
