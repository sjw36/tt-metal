# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""An mHC site's ``hc_post`` as the epilogue of its sublayer's last program
(``V41_SK_MHC=...,post``). The residual block offers ``(residual, post, comb)`` before it calls the sublayer; the
sublayer's last program claims it, builds the new streams as well as its output and delivers them; the block
collects them and skips its own ``hc_post``. Nothing offered is claimed by a program that does not know it, and an
offer nobody claimed is dropped at collection (the block then runs ``hc_post`` as before)."""

import os

import ttnn

SK_POST = "post" in frozenset(p for p in os.environ.get("V41_SK_MHC", "").split(",") if p)
_offer = None
_result = None
CHECK = int(os.environ.get("V41_SK_POST_CHECK", "0"))  # eager calls checked (keep within the eager steps)
_checked = [0]


def offer(residual, post, comb) -> None:
    global _offer, _result
    _offer, _result = (residual, post, comb), None


def claim():
    global _offer
    o, _offer = _offer, None
    return o


def deliver(streams) -> None:
    global _result
    _result = streams


def collect():
    """The delivered streams, or None (then the caller runs ``hc_post``); clears the offer either way."""
    global _offer, _result
    r, _offer, _result = _result, None, None
    return r


def maybe_check(label, h, offered, streams) -> None:
    if _checked[0] < CHECK:
        _checked[0] += 1
        check(label, h, offered, streams)


def check(label, h, offered, streams) -> None:
    """Eager: the delivered streams against ``fused_hc_post`` on the same operands, word for word."""
    from loguru import logger

    from models.demos.deepseek_v3_d_p.tt.v41.mhc import fused_hc_post

    ref = fused_hc_post(h, *offered, 4)
    differ = 0
    for a, b in zip(ttnn.get_device_tensors(streams), ttnn.get_device_tensors(ref)):
        differ += int((ttnn.to_torch(a).view(-1) != ttnn.to_torch(b).view(-1)).sum())
    ttnn.deallocate(ref)
    logger.info(f"V41_SK_POST check {label}: words differing from fused_hc_post {differ}")
