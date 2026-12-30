import random
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pytest

from sim.alloc import Buddy, FirstFit
from sim.engine import EngineConfig, Simulator, StepModel
from sim.sharing import _blocksteps, beam_savings_from_lineage, parallel_sampling_savings
from sim.workload import Req, get_pool, make_trace, poisson_arrivals
from sim.experiments import sustainable_rate


# ----------------------------------------------------------------- allocators
@pytest.mark.parametrize("A", [FirstFit, Buddy])
def test_allocator_conserves_and_coalesces(A):
    rng = random.Random(1)
    cap = 3000
    a = A(cap)
    live = []
    for _ in range(4000):
        if live and rng.random() < 0.5:
            st, sz = live.pop(rng.randrange(len(live)))
            a.release(st, sz)
        else:
            got = a.alloc(rng.randint(1, 400))
            if got:
                live.append(got)
        assert a.free_total() + sum(sz for _, sz in live) == cap
        # no overlaps
        spans = sorted(live)
        assert all(s0 + z0 <= s1 for (s0, z0), (s1, _) in zip(spans, spans[1:]))
    for st, sz in live:
        a.release(st, sz)
    assert a.free_total() == cap
    assert a.largest_free() == (cap if A is FirstFit else 2048)  # buddy keeps 2048+512+256+128+32+16+8


def test_buddy_rounds_up():
    assert Buddy(1024).alloc(100) == (0, 128)


def test_firstfit_external_fragmentation_exists():
    a = FirstFit(100)
    xs = [a.alloc(10) for _ in range(10)]
    for x in xs[::2]:
        a.release(*x)                       # 50 free, in 10-slot holes
    assert a.free_total() == 50 and a.largest_free() == 10
    assert a.alloc(20) is None              # fits in total, not contiguously


# --------------------------------------------------------------------- engine
def _pool(kind="synthetic-sharegpt", n=3000):
    return get_pool(kind, n, 0)[0]


@pytest.mark.parametrize("pol", ["paged", "orca_oracle", "orca_pow2", "orca_max"])
def test_invariants_under_load(pol):
    cfg = EngineConfig(policy=pol, capacity=6000, debug=True)
    reqs = make_trace(_pool(), 6.0, 60, 3)
    r = Simulator(cfg).run(reqs, 400)         # debug=True asserts memory conservation every step
    assert r["n_finished"] + r["n_unfinished"] == len(reqs) > 0
    if pol != "orca_max":                     # orca_max holds only 2 sequences at this capacity
        assert r["n_unfinished"] == 0


def test_low_load_latency_is_just_service_time():
    sm = StepModel()
    reqs = [Req(0, 0.0, 100, 50)]
    for pol in ("paged", "orca_max", "orca_oracle"):
        r = Simulator(EngineConfig(policy=pol), sm).run(reqs, 100)
        # prefill step + 49 decode steps, one request alone
        exp = sm.time(100, 0, 0) + sum(sm.time(0, 1, 100 + k) for k in range(1, 50))
        assert r["norm_latency"] == pytest.approx(exp / 50, rel=1e-9)


def test_same_trace_is_deterministic():
    reqs = make_trace(_pool(), 5.0, 60, 7)
    a = Simulator(EngineConfig(policy="paged")).run(reqs, 300)
    b = Simulator(EngineConfig(policy="paged")).run(reqs, 300)
    assert a["norm_latency"] == b["norm_latency"] and a["n_recompute"] == b["n_recompute"]


def test_paged_wastes_little_orca_max_wastes_a_lot():
    reqs = make_trace(_pool(), 6.0, 200, 1)
    res = {p: Simulator(EngineConfig(policy=p)).run(reqs, 300) for p in ("paged", "orca_max", "orca_oracle")}
    p, m, o = res["paged"], res["orca_max"], res["orca_oracle"]
    assert p["sat_internal_frac"] < 0.04                       # only last-block slack
    assert p["sat_actual_frac"] > 0.9
    assert m["sat_actual_frac"] < 0.35                          # max-length reservation
    assert p["sat_actual_frac"] > o["sat_actual_frac"] > m["sat_actual_frac"]
    assert o["sat_internal_frac"] < 0.01                        # oracle reserves exactly
    assert p["avg_batch"] > o["avg_batch"] > m["avg_batch"]


def test_block_size_internal_fragmentation_grows():
    reqs = make_trace(_pool("synthetic-alpaca"), 8.0, 100, 2)
    fr = [Simulator(EngineConfig(policy="paged", block_size=b)).run(reqs, 300)["internal_frac"]
          for b in (1, 16, 256)]
    assert fr[0] == 0 and fr[0] < fr[1] < fr[2]


@pytest.mark.parametrize("mode", ["recompute", "swap"])
def test_preemption_still_completes_everything(mode):
    cfg = EngineConfig(policy="paged", capacity=2100, swap_capacity=6000, preempt=mode, debug=True)
    reqs = make_trace(_pool(), 6.0, 40, 5)
    r = Simulator(cfg).run(reqs, 2000)
    assert r["n_unfinished"] == 0 and r["n_finished"] == len(reqs)
    assert (r["n_recompute"] if mode == "recompute" else r["n_swap"]) > 0


def test_oversubscribed_run_reports_unfinished_not_hang():
    r = Simulator(EngineConfig(policy="orca_max")).run(make_trace(_pool(), 30.0, 30, 1), 40)
    assert r["n_unfinished"] > 0 and r["norm_latency"] > r["norm_latency_finished_only"]


def test_static_policies_run_and_oracle_batches_more():
    reqs = make_trace(_pool(), 3.0, 120, 4)
    a = Simulator(EngineConfig(policy="static_max")).run(reqs, 400)
    b = Simulator(EngineConfig(policy="static_oracle")).run(reqs, 400)
    assert b["avg_batch"] >= a["avg_batch"]


def test_capacity_smaller_than_max_len_rejected():
    with pytest.raises(AssertionError):
        Simulator(EngineConfig(capacity=1000))


# -------------------------------------------------------------------- sharing
def test_blocksteps_matches_bruteforce():
    for P, O, B in [(5, 7, 4), (16, 16, 16), (1, 1, 16), (33, 40, 8)]:
        brute = sum(-(-(P + t) // B) for t in range(1, O + 1))
        assert _blocksteps(P, O, B) == brute


def test_sharing_savings_properties():
    pool = _pool()
    s2, s4, s6 = (parallel_sampling_savings(pool, n, 16, 300, 0) for n in (2, 4, 6))
    assert 0 < s2 < s4 < s6 < 1
    assert parallel_sampling_savings(pool, 1, 16, 300, 0) == pytest.approx(0, abs=1e-12)
    # prompts shorter than one block share nothing
    assert parallel_sampling_savings([(5, 40)], 4, 16, 50, 0) == pytest.approx(0, abs=1e-12)


def test_beam_lineage_all_same_parent():
    # every beam extends beam 0 each step: histories differ only in the newest token
    k, T, P, B = 4, 8, 16, 4
    parents = [[0] * k for _ in range(T)]
    shared, unshared, sav = beam_savings_from_lineage(parents, P, B)
    # hand count: step t has nblocks=ceil((16+t)/4); all blocks except the one holding the newest
    # token are shared (1 copy); that last block has k distinct copies
    exp_shared = sum((-(-(P + t) // B) - 1) + k for t in range(1, T + 1))
    assert shared == exp_shared and unshared == k * sum(-(-(P + t) // B) for t in range(1, T + 1))
    assert 0 < sav < 1


def test_beam_lineage_identity_parents_share_only_prompt():
    k, T, P, B = 3, 6, 8, 4        # beam j always extends beam j: nothing shared after the prompt
    parents = [list(range(k)) for _ in range(T)]
    shared, unshared, _ = beam_savings_from_lineage(parents, P, B)
    exp = sum(P // B + k * (-(-(P + t) // B) - P // B) for t in range(1, T + 1))
    assert shared == exp


# ------------------------------------------------------------------- workload
def test_poisson_rate_roughly_right():
    n = len(poisson_arrivals(5.0, 2000, 0))
    assert abs(n / 2000 - 5.0) < 0.3


def test_sustainable_rate_interpolates():
    rows = [{"policy": "x", "rate": r, "norm_latency": l} for r, l in [(1, 0.2), (2, 0.6), (3, 1.4)]]
    r, flag = sustainable_rate(rows, "x", 1.0)
    assert flag == "ok" and r == pytest.approx(2.5)


def test_calibration_fit_recovers_known_coefficients():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "gpu"))
    from calibrate_step_time import fit_step_model
    rng = np.random.default_rng(0)
    t0, cp, cd, ckv, G = 0.012, 1.2e-4, 5e-5, 7e-7, 48
    rows = []
    for n in (1, 2, 4, 8, 16, 32, 48):
        for L in (32, 128, 512, 1024, 1536):
            if n * L > 8192:
                continue
            ctx = n * (L + 1 + G / 2)
            rows.append({"n": n, "L": L, "sum_ctx": ctx,
                         "t_prefill": (t0 + cp * n * L + cd * n) * (1 + rng.normal(0, 0.01)),
                         "t_decode_step": (t0 + cd * n + ckv * ctx) * (1 + rng.normal(0, 0.01))})
    m, d = fit_step_model(rows)
    assert m["t0"] == pytest.approx(t0, rel=0.1) and m["c_kv"] == pytest.approx(ckv, rel=0.1)
    assert m["c_prefill"] == pytest.approx(cp, rel=0.1) and m["c_decode"] == pytest.approx(cd, rel=0.25)
    assert d["R2_decode"] > 0.98 and d["R2_prefill"] > 0.98
