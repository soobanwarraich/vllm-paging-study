"""Experiment drivers. Each returns plain rows (list of dicts) for CSV/plots."""
import math

from .engine import EngineConfig, Simulator, StepModel, POLICIES
from .sharing import parallel_sampling_savings
from .workload import make_trace

ORDER = ["paged", "orca_oracle", "orca_pow2", "orca_max", "static_max"]


def run_one(policy, pool, rate, duration, seed, step, drain=1.5, **cfg_kw):
    reqs = make_trace(pool, rate, duration, seed)
    cfg = EngineConfig(policy=policy, **cfg_kw)
    r = Simulator(cfg, step).run(reqs, max_time=duration * drain)
    r["rate"] = rate
    r["n_requests"] = len(reqs)
    return r


def latency_vs_rate(pool, policies, rates, duration, seed, step, **cfg_kw):
    return [run_one(p, pool, rt, duration, seed, step, **cfg_kw) for p in policies for rt in rates]


def sustainable_rate(rows, policy, thr):
    """Highest rate whose mean normalized latency <= thr (linear interpolation
    to the first crossing). Returns (rate, flag) with flag in {'ok','>max','<min'}."""
    rs = sorted((r["rate"], r["norm_latency"]) for r in rows if r["policy"] == policy)
    if rs[0][1] > thr:
        return rs[0][0], "<min"
    for (r0, l0), (r1, l1) in zip(rs, rs[1:]):
        if l1 > thr:
            return r0 + (thr - l0) / (l1 - l0) * (r1 - r0), "ok"
    return rs[-1][0], ">max"


def waste_breakdown(pool, rate, duration, seed, step, policies=("orca_max", "orca_pow2", "orca_oracle", "paged"), **kw):
    rows = []
    for p in policies:
        r = run_one(p, pool, rate, duration, seed, step, **kw)
        rows.append({"policy": p, "rate": rate, **{k: r.get(f"sat_{k}_frac") for k in ("actual", "reservation", "internal", "free")},
                     "saturated_time_seen": r.get("sat_actual_frac") is not None})
    return rows


def block_sweep(pool, rate, duration, seed, step, sizes=(1, 2, 4, 8, 16, 32, 64, 128, 256), **kw):
    rows = []
    for b in sizes:
        r = run_one("paged", pool, rate, duration, seed, step, block_size=b, **kw)
        r["block_size"] = b
        rows.append(r)
    return rows


def swap_vs_recompute(pool, rate, duration, seed, step, sizes=(1, 2, 4, 8, 16, 32, 64, 128, 256), ctx_tokens=512, **kw):
    """(a) analytic per-preemption cost model, (b) end-to-end under memory pressure."""
    micro, e2e = [], []
    base = EngineConfig(**kw)
    for b in sizes:
        nb = -(-ctx_tokens // b)
        swap = 2 * nb * (b * base.kv_bytes_per_token / base.pcie_bw + base.swap_block_overhead)  # out + in
        recomp = step.time(ctx_tokens, 0, 0)
        micro.append({"block_size": b, "swap_s": swap, "recompute_s": recomp})
        for mode in ("recompute", "swap"):
            r = run_one("paged", pool, rate, duration, seed, step, block_size=b, preempt=mode, **kw)
            e2e.append({"block_size": b, "mode": mode, "norm_latency": r["norm_latency"],
                        "n_recompute": r["n_recompute"], "n_swap": r["n_swap"]})
    return micro, e2e


def sharing_rows(pools, ns=(2, 4, 6), B=16, num_requests=1500, seed=0):
    return [{"workload": name, "n": n, "savings": parallel_sampling_savings(pool, n, B, num_requests, seed)}
            for name, pool in pools.items() for n in ns]
