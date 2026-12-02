#!/usr/bin/env python3
"""ops/isobyte: byte calculator, GGUF/safetensors header readers, allocator invariants, ggml quant-error probe.

CPU only, < 1 min, < 1 GiB RSS. Synthetic inputs everywhere; the real-header checks run only if $V41_WORK and the
teacher exist (they read headers, never weights).

    systemd-run --user --scope -q -p MemoryMax=6G nice -n 19 python3 -m pytest -q ops/tests/test_isobyte.py
"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ops.isobyte import budget as BU  # noqa: E402

V41 = dict(n_layers=40, first_dense=0, n_experts=384, topk=6, dim=5120, inter=2304, source="MXFP4",
           name="DeepSeek-V4.1-Flash-1017")


@pytest.fixture(autouse=True)
def _v41():
    BU.configure(V41)
    yield
    BU.configure(V41)


# ----------------------------------------------------------------------------- byte model
def test_level_bytes_match_shipped_builds():
    assert BU.level_bytes("MXFP4") == 18_800_640            # teacher header, every expert
    assert BU.level_bytes("Q2_K") == 11_612_160             # s07 / thor A192
    assert BU.level_bytes("Q3_K") == 15_206_400
    assert BU.level_bytes("PRUNED") == 0
    # A192 = 28 x Q2_K + 9 x Q3_K + 3 x (Q2_K gate|up, Q3_K down) layers at 192 experts
    a192 = 192 * (28 * BU.level_bytes("Q2_K") + 9 * BU.level_bytes("Q3_K") + 3 * BU.level_bytes("Q2_K/Q3_K"))
    assert a192 == BU.A192_EXPERT_BYTES == 96_082_329_600
    assert abs(BU.bpw("MXFP4") - 4.25) < 1e-12 and abs(BU.bpw("KT2") - 2.125) < 1e-12


def test_never_quantize_upward_from_fp4():
    lv = set(BU.LEVELS)
    for f in ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_XS", "FP8", "NVFP4"):
        assert f not in lv, f
    assert "MXFP4" in lv
    with pytest.raises(ValueError):
        BU.row_bytes("Q4_K", 5120)


def test_fp8_source_allows_levels_above_4_bits():
    BU.configure(dict(n_layers=47, first_dense=1, n_experts=288, topk=8, dim=6144, inter=2048, source="FP8", name="glm"))
    lv = BU.ladder("gguf")
    assert "Q4_K" in lv and "Q6_K" in lv and "FP8" in lv
    assert "Q8_0" not in lv                                   # 8.5 bpw > the FP8 source: refused
    assert BU.N_LAYERS == 46 and BU.N_EXPERTS == 288
    # FP8 level = e4m3 codes + one fp32 per 128x128 block, per projection
    assert BU.level_bytes("FP8") == 3 * 6144 * 2048 + 3 * 16 * 48 * 4


def test_ladders_are_runtime_specific_and_sorted():
    cu, gg = BU.ladder("cuda"), BU.ladder("gguf")
    assert cu[0] == gg[0] == "PRUNED"
    assert "KT2" in cu and "KT2" not in gg and "IQ2_XXS" in gg and "IQ2_XXS" not in cu
    for lad in (cu, gg):
        b = [BU.level_bytes(x) for x in lad]
        assert b == sorted(b)


def test_uniform_point_reproduces_a192_and_respects_budget():
    B = BU.iso_budget_a192()
    u = BU.uniform_point(192, B, "cuda")
    assert u["fits"] and u["expert_bytes"] == BU.A192_EXPERT_BYTES and u["slack_bytes"] >= 0
    for n in (224, 256, 288, 320, 384):
        for rt in ("cuda", "gguf"):
            u = BU.uniform_point(n, B, rt)
            if u["fits"]:
                assert u["used_bytes"] <= B
    assert not BU.uniform_point(384, B, "gguf")["fits"]       # 1.413 bpw < IQ1_S 1.5625: nothing fits
    assert not BU.uniform_point(256, B, "cuda")["fits"]       # KT2 misses by 0.004 bpw at the A192 line


def test_level_read_seconds_uses_measured_kernels():
    # KT2 is fewer bytes than Q2_K but slower to stream on today's generic trellis kernel
    assert BU.level_bytes("KT2") < BU.level_bytes("Q2_K")
    assert BU.level_read_seconds("KT2", "cuda") > BU.level_read_seconds("Q2_K", "cuda")
    assert BU.level_read_seconds("PRUNED", "cuda") == 0.0


# ----------------------------------------------------------------------------- header readers
def _write_st(path: Path, tensors: dict):
    h, off = {}, 0
    for k, (dt, shape, nb) in tensors.items():
        h[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    hj = json.dumps(h).encode()
    path.write_bytes(struct.pack("<Q", len(hj)) + hj + b"\0" * off)


def test_safetensors_categories():
    d = Path(tempfile.mkdtemp())
    _write_st(d / "a.safetensors", {
        "layers.3.ffn.experts.7.w1.weight": ("I8", [2304, 2560], 10),
        "model.layers.3.mlp.experts.7.gate_proj.weight": ("F8_E4M3", [2048, 6144], 11),
        "layers.1.engram.embed.weight": ("F8_E4M3", [4, 256], 12),
        "layers.1.engram.wkv.weight": ("F8_E4M3", [4, 4], 13),
        "layers.3.ffn.gate.weight": ("BF16", [384, 5120], 14),
        "mtp.0.attn.wq_a.weight": ("F8_E4M3", [1, 1], 15),
        "layers.3.attn.wq_a.weight": ("F8_E4M3", [1, 1], 16),
    })
    h = BU.st_header(d / "a.safetensors")
    cats = {k: BU.category(k) for k in h}
    assert cats["layers.3.ffn.experts.7.w1.weight"] == "routed_experts"
    assert cats["model.layers.3.mlp.experts.7.gate_proj.weight"] == "routed_experts"
    assert cats["layers.1.engram.embed.weight"] == "engram_table"
    assert cats["layers.1.engram.wkv.weight"] == "engram_small"
    assert cats["layers.3.ffn.gate.weight"] == "router"
    assert cats["mtp.0.attn.wq_a.weight"] == "dspark_drafter"
    assert cats["layers.3.attn.wq_a.weight"] == "attention"
    assert BU.EXPERT_RE.match("model.layers.3.mlp.experts.7.down_proj.weight_scale_inv")


def _write_gguf(path: Path, tensors: list):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), 1)
    out += s("general.architecture") + struct.pack("<I", 8) + s("deepseek41")
    for name, t, ne in tensors:
        out += s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", x) for x in ne)
        out += struct.pack("<I", t) + struct.pack("<Q", 0)
    path.write_bytes(out)


def test_gguf_reader_bytes():
    d = Path(tempfile.mkdtemp())
    _write_gguf(d / "x.gguf", [("blk.3.ffn_gate_exps.weight", 17, (5120, 2304, 192)),   # IQ2_XS
                               ("blk.3.ffn_down_exps.weight", 22, (2304, 5120, 192)),   # IQ2_S
                               ("blk.3.attn_q_a.weight", 8, (5120, 1280))])            # Q8_0
    t = {n: (ty, ne, nb) for n, ty, ne, nb in BU.gguf_tensors(d / "x.gguf")}
    assert t["blk.3.ffn_gate_exps.weight"][2] == 192 * 2304 * BU.row_bytes("IQ2_XS", 5120)
    assert t["blk.3.ffn_down_exps.weight"][2] == 192 * 5120 * BU.row_bytes("IQ2_S", 2304)
    assert t["blk.3.attn_q_a.weight"][2] == 5120 * 1280 // 32 * 34
    inv = BU.gguf_inventory(d)
    assert inv["by_category"]["routed_experts"] == t["blk.3.ffn_gate_exps.weight"][2] + t["blk.3.ffn_down_exps.weight"][2]
    assert BU.verify(None, None, inv)


# ----------------------------------------------------------------------------- allocator
def _small_model(rng, L=3, E=24, B=8, **kw):
    from ops.isobyte import solver as S
    BU.configure(dict(n_layers=L, first_dense=0, n_experts=E, topk=2, dim=256, inter=256, source="MXFP4", name="t"))
    sm = rng.gamma(0.6, 1.0, size=(L, B, E))
    sm[:, :, 0] *= 30                                              # a super-expert-like heavy hitter
    bank = {"sum": sm, "sq": sm ** 2, "gat": sm, "cnt": rng.integers(10, 100, size=(L, B, E)).astype(float),
            "buckets": list(S.GUARDED)}
    levels = BU.ladder("cuda")
    eps = np.zeros((L, len(levels)))
    for j, lv in enumerate(levels):
        if lv not in ("PRUNED", "MXFP4"):
            eps[:, j] = 0.07 * 4.0 ** (2.625 - BU.bpw(*BU.ALL_LEVELS[lv]))
    kappa = {b: 1.0 for b in S.GUARDED}
    return S, S.Model(bank, levels, eps, kappa, 0.5, **kw), levels


def test_solver_respects_budget_floor_and_guards():
    rng = np.random.default_rng(0)
    L, E = 3, 24
    never = np.zeros((L, E), bool)
    never[:, 1] = True
    pin = np.zeros((L, E), bool)
    pin[:, 0] = True
    S, M, levels = _small_model(rng, L, E, never=never | pin, pin=pin)
    budget = L * 16 * (BU.level_bytes("Q2_K") + BU.router_bytes_per_expert())
    floor = 12
    for gran in ("layer", "two_pool", "free"):
        r = S.solve(M, budget, granularity=gran, runtime="cuda", floor=floor, counts=[12, 16, 20, 24])
        assert r["feasible"], gran
        ev, idx = r["eval"], r["idx"]
        assert ev["resident_bytes"] <= budget, gran
        assert min(ev["kept_per_layer"]) >= floor, gran
        assert (idx[:, 1] > 0).all(), gran                            # never pruned
        if gran != "two_pool":
            assert (idx[:, 0] == levels.index("MXFP4")).all(), gran   # pinned at the source level
        assert ev["guard_violations"] == 0 or gran == "two_pool"


def test_free_relaxation_is_no_worse_than_layer():
    rng = np.random.default_rng(1)
    S, M, _ = _small_model(rng)
    budget = 3 * 16 * (BU.level_bytes("Q2_K") + BU.router_bytes_per_expert())
    lay = S.solve(M, budget, granularity="layer", runtime="cuda", floor=12, counts=[12, 16, 20, 24])
    fre = S.solve(M, budget, granularity="free", runtime="cuda", floor=12)
    assert fre["eval"]["pred_kl_weighted"] <= lay["eval"]["pred_kl_weighted"] * 1.02


def test_caps_are_enforced_or_reported_infeasible():
    rng = np.random.default_rng(2)
    S, M, _ = _small_model(rng)
    budget = 3 * 16 * (BU.level_bytes("Q2_K") + BU.router_bytes_per_expert())
    caps = {b: 1e-9 for b in S.GUARDED}                               # impossible
    r = S.solve(M, budget, granularity="layer", runtime="cuda", floor=12, caps=caps, counts=[12, 16])
    assert not r["feasible"]


def test_proxy_rank_tools():
    from ops.isobyte import solver as S
    assert S.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert S.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    fr = np.ones((2, 3, 4)) / 8
    kept = np.array([[1, 1, 0, 0], [1, 1, 1, 1]], bool)
    assert np.allclose(S.prune_fraction(fr, kept), 2 / 8)


# ----------------------------------------------------------------------------- ggml quant-error probe
LIB = REPO / "llamacpp" / "llama.cpp" / "build-thor" / "bin" / "libggml-base.so"


@pytest.mark.skipif(not LIB.exists(), reason="libggml-base.so not built")
def test_ggml_roundtrip_error_orders_by_bits():
    from ops.isobyte import qerr_probe as Q
    gg = Q.Ggml(LIB)
    rng = np.random.default_rng(0)
    W = (rng.standard_normal((16, 512)) * 0.02).astype(np.float32)
    a = rng.uniform(0.5, 2.0, 512).astype(np.float32)
    e = {f: Q.rel_err(W, gg.roundtrip(f, W, a), a) for f in ("IQ1_S", "IQ2_XXS", "Q2_K", "Q3_K")}
    assert e["IQ1_S"] > e["IQ2_XXS"] > e["Q2_K"] > e["Q3_K"] > 0
    assert gg.row_size("Q2_K", 512) == BU.row_bytes("Q2_K", 512)
    assert gg.row_size("IQ2_XS", 512) == BU.row_bytes("IQ2_XS", 512)


# ----------------------------------------------------------------------------- real headers (optional)
@pytest.mark.skipif(not (BU.WORK / "thor" / "A192" / "thor.json").exists(), reason="no $V41_WORK")
def test_real_headers_verify():
    thor = BU.thor_inventory(BU.WORK / "thor" / "A192")
    assert thor["by_category"]["routed_experts"] == BU.A192_EXPERT_BYTES
    assert BU.verify(None, thor, None)
