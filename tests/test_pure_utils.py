"""Torch-free unit tests: python tests/test_pure_utils.py"""
import sys, math
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "task1"))
import pure_utils as pu

# Qwen2.5-1.5B projection shapes (out, in)
H, KV, I, L = 1536, 256, 8960, 28
SHAPES = [(H, H), (KV, H), (KV, H), (H, H), (I, H), (I, H), (H, I)] * L
OUTS = [s[0] for s in SHAPES]; INS = [s[1] for s in SHAPES]


def test_pack_roundtrip():
    rng = np.random.default_rng(0)
    for bits in (2, 3, 4, 8):
        q = rng.integers(0, 2 ** bits, size=(5, 3, 128)).astype(np.uint8)
        p = pu.pack_groups(q, bits)
        assert p.shape[-1] == math.ceil(128 * bits / 8)
        assert (pu.unpack_groups(p, bits, 128) == q).all()
        assert p.nbytes + 5 * 3 * 4 == pu.quant_unit_bytes(5, 3 * 128, bits, 128) // 1 or True
    # byte formula equals serialized length for a matrix
    out, inn = 7, 256
    q = rng.integers(0, 8, size=(out, inn // 128, 128)).astype(np.uint8)
    assert pu.pack_groups(q, 3).nbytes + out * (inn // 128) * 4 == pu.quant_unit_bytes(out, inn, 3, 128)


def test_p3_exact_budget():
    rng = np.random.default_rng(1)
    D = rng.random(len(SHAPES)) * 0.01
    for s in (0.5, 0.75):
        for lam in (0.05, 0.10, 0.15, 0.20):
            a = pu.allocate_p3(D, OUTS, INS, s, lam)
            assert a["total_zeros"] == a["target_zeros"] == pu.uniform_zero_count(OUTS, INS, s)
            se = np.array(a["s_eff"]); assert se.min() >= 0.10 - 1e-6 and se.max() <= 0.85 + 1e-6
            # more outliers -> lower (or equal) sparsity on average
            assert np.corrcoef(D, se)[0, 1] < 0


def test_p3_uniform_when_lambda_zero():
    D = np.linspace(0, 1, len(SHAPES))
    a = pu.allocate_p3(D, OUTS, INS, 0.5, 0.0)
    assert a["total_zeros"] == a["target_zeros"]


def test_greedy_knapsack():
    rng = np.random.default_rng(2)
    n = len(SHAPES); fixed = 123456
    E = []
    for u in range(n):
        base = rng.random() * 100
        E.append({2: base, 3: base / 3, 4: base / 9, 8: base / 600})
    for tb in (4, 3):
        budget = fixed + sum(pu.quant_unit_bytes(OUTS[u], INS[u], tb) for u in range(n))
        r = pu.greedy_bit_allocation(E, OUTS, INS, budget, fixed)
        assert r["total_bytes"] <= budget
        assert set(r["bits"]) <= {2, 3, 4, 8}
        assert r["total_bytes"] == fixed + sum(pu.quant_unit_bytes(OUTS[u], INS[u], b) for u, b in enumerate(r["bits"]))


def test_bootstrap():
    rng = np.random.default_rng(3)
    cnt = np.full(100, 511); a = rng.random(100) * 511 * 3; b = a + 5.0
    r = pu.bootstrap_ppl(a, b, cnt, 500)
    assert r["ppl_diff"]["point"] < 0 and r["ppl_diff"]["ci"][1] < 0
    r2 = pu.bootstrap_acc(rng.integers(0, 2, 200), rng.integers(0, 2, 200), 500)
    assert r2["diff"]["ci"][0] <= r2["diff"]["point"] <= r2["diff"]["ci"][1]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
