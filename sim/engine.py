"""Iteration-level serving simulator with pluggable KV-cache memory policies.

Policies (all share the same scheduler loop, differing ONLY in memory handling):
  orca_oracle  contiguous reservation of prompt+true_output   (knows output length)
  orca_pow2    contiguous reservation of prompt+nextpow2(true_output)
  orca_max     contiguous reservation of max_len per request
  paged        PagedAttention-style: on-demand fixed-size blocks, FCFS,
               preemption by recompute (or swap), all-or-nothing per sequence
  static_max   request-level (FasterTransformer-like) batching, max_len per request
  static_oracle same, but reserves the batch's max (prompt+output) per request

Time is advanced by a linear step-time model (see StepModel). Until it is
calibrated against real vLLM runs (gpu/calibrate_step_time.py), absolute times
are PRIORS, not measurements.
"""
import bisect
import math
from collections import defaultdict, deque
from dataclasses import dataclass, asdict

from .alloc import Buddy, FirstFit

POLICIES = ("paged", "orca_oracle", "orca_pow2", "orca_max", "static_max", "static_oracle")


def _key(s):
    return (s.arrival, s.rid)


@dataclass
class StepModel:
    # PRIORS from a roofline estimate for OPT-2.7B fp16 on an RTX 4070 Super
    # (5.3 GB weights / ~504 GB/s ~= 10.5 ms; ~5.4 GFLOP/token prefill at ~40 TFLOP/s
    # effective; KV read 320 KB/token / 504 GB/s). Replace via calibration.
    t0: float = 0.0105
    c_prefill: float = 1.4e-4
    c_decode: float = 3.0e-5
    c_kv: float = 6.5e-7
    calibrated: bool = False

    def time(self, prefill_tokens, n_dec, sum_ctx):
        return self.t0 + self.c_prefill * prefill_tokens + self.c_decode * n_dec + self.c_kv * sum_ctx


@dataclass
class EngineConfig:
    policy: str = "paged"
    capacity: int = 14000          # KV slots (tokens); take from vLLM's startup log
    max_len: int = 2048
    block_size: int = 16
    max_seqs: int = 256
    max_batched_tokens: int = 8192  # prefill tokens admitted per iteration (match --max-num-batched-tokens)
    allocator: str = "firstfit"    # 'firstfit' | 'buddy' (paper's Orca used buddy)
    preempt: str = "recompute"     # 'recompute' | 'swap'
    swap_capacity: int = 14000     # CPU swap space in token slots
    kv_bytes_per_token: int = 327680
    pcie_bw: float = 24e9
    swap_block_overhead: float = 5.1e-4   # s per block: 2*layers copies * ~8us (PRIOR)
    watermark: float = 0.01
    debug: bool = False


class Seq:
    __slots__ = ("rid", "arrival", "prompt", "output", "ctx", "gen", "R", "Rreal",
                 "F", "start", "nblocks", "preempts", "finish")

    def __init__(self, r, cfg):
        self.rid, self.arrival, self.prompt, self.output = r.rid, r.arrival, r.prompt, r.output
        self.ctx = 0
        self.gen = 0
        self.F = r.prompt + r.output - 1           # KV tokens stored at the very end
        p = cfg.policy
        if p == "orca_oracle":
            self.R = r.prompt + r.output
        elif p == "orca_pow2":
            self.R = min(cfg.max_len, r.prompt + (1 << max(0, (r.output - 1).bit_length())))
        else:
            self.R = cfg.max_len
        self.Rreal = 0
        self.start = -1
        self.nblocks = 0
        self.preempts = 0
        self.finish = None


class Simulator:
    def __init__(self, cfg, step=None):
        assert cfg.policy in POLICIES, cfg.policy
        assert cfg.capacity >= cfg.max_len, "capacity must hold one max-length sequence"
        self.cfg = cfg
        self.step = step or StepModel()

    # ------------------------------------------------------------------ static
    def _run_static(self, reqs, max_time):
        cfg, sm = self.cfg, self.step
        seqs = sorted((Seq(r, cfg) for r in reqs), key=_key)
        i, now, done = 0, 0.0, []
        busy_batch_time = 0.0
        while i < len(seqs) and now < max_time:
            if seqs[i].arrival > now:
                now = seqs[i].arrival
            batch, mx = [], 0
            while i < len(seqs) and seqs[i].arrival <= now and len(batch) < cfg.max_seqs:
                s = seqs[i]
                if cfg.policy == "static_max":
                    ok = (len(batch) + 1) * cfg.max_len <= cfg.capacity
                else:
                    ok = (len(batch) + 1) * max(mx, s.prompt + s.output) <= cfg.capacity
                if not ok:
                    break
                batch.append(s)
                mx = max(mx, s.prompt + s.output)
                i += 1
            assert batch, "static batch could not admit a single request"
            b = len(batch)
            mp = max(s.prompt for s in batch)
            mo = max(s.output for s in batch)
            t = sm.time(b * mp, 0, 0)                       # padded prefill (+ first token)
            k = mo - 1                                      # padded decode steps
            t += k * (sm.t0 + sm.c_decode * b) + sm.c_kv * b * (k * mp + k * (k + 1) / 2)
            busy_batch_time += b * t
            now += t
            for s in batch:
                s.finish = now
                done.append(s)
        unfinished = seqs[len(done):]
        return self._summarize(done, unfinished, now, None, 0, 0, busy_batch_time / max(now, 1e-9))

    # --------------------------------------------------------------- iteration
    def run(self, reqs, max_time):
        cfg, sm = self.cfg, self.step
        if cfg.policy.startswith("static"):
            return self._run_static(reqs, max_time)
        paged = cfg.policy == "paged"
        B = cfg.block_size
        cap = cfg.capacity
        total_blocks = cap // B
        free_blocks = total_blocks
        wm = max(1, math.ceil(cfg.watermark * total_blocks)) if paged else 0
        alloc = None if paged else (Buddy(cap) if cfg.allocator == "buddy" else FirstFit(cap))
        assert not paged or total_blocks * B >= cfg.max_len

        pending = deque(sorted((Seq(r, cfg) for r in reqs), key=_key))
        queue, running, swapped, done = [], [], [], []
        swap_used = 0
        sumR = sumF = sctx = 0
        acc = defaultdict(float)
        n_recompute = n_swap = 0
        now = 0.0

        def swap_time(nb):
            return nb * (B * cfg.kv_bytes_per_token / cfg.pcie_bw + cfg.swap_block_overhead)

        while True:
            while pending and pending[0].arrival <= now:
                bisect.insort(queue, pending.popleft(), key=_key)
            if not running and not queue and not swapped:
                if not pending:
                    break
                now = pending[0].arrival
                continue
            if now >= max_time:
                break
            extra = 0.0
            preempted = False

            # ---- paged: grow running sequences, preempting from the tail if needed
            if paged:
                i = 0
                while i < len(running):
                    s = running[i]
                    if s.ctx + 1 > s.nblocks * B:
                        self_gone = False
                        while free_blocks == 0:
                            v = running.pop()
                            sctx -= v.ctx
                            v.preempts += 1
                            preempted = True
                            if cfg.preempt == "swap" and swap_used + v.nblocks * B <= cfg.swap_capacity:
                                swap_used += v.nblocks * B
                                free_blocks += v.nblocks
                                bisect.insort(swapped, v, key=_key)
                                extra += swap_time(v.nblocks)
                                n_swap += 1
                            else:
                                free_blocks += v.nblocks
                                v.nblocks = 0
                                v.ctx = 0
                                bisect.insort(queue, v, key=_key)
                                n_recompute += 1
                            if v is s:
                                self_gone = True
                                break
                        if self_gone:
                            continue
                        free_blocks -= 1
                        s.nblocks += 1
                    i += 1
                # swap-in (only when nothing was preempted this iteration)
                while swapped and not preempted:
                    s = swapped[0]
                    need = -(-(s.ctx + 1) // B)
                    if free_blocks - need < wm or len(running) >= cfg.max_seqs:
                        break
                    swapped.pop(0)
                    free_blocks -= need
                    swap_used -= s.nblocks * B
                    extra += swap_time(s.nblocks)
                    s.nblocks = need
                    bisect.insort(running, s, key=_key)
                    sctx += s.ctx

            # ---- admission (prefill)
            new, pf = [], 0
            if not (paged and (swapped or preempted)):
                while queue and len(running) + len(new) < cfg.max_seqs:
                    s = queue[0]
                    L = s.prompt + s.gen
                    if new and pf + L > cfg.max_batched_tokens:
                        break
                    if paged:
                        need = -(-L // B)
                        if free_blocks < need or (free_blocks - need < wm and (running or new)):
                            break
                        free_blocks -= need
                        s.nblocks = need
                    else:
                        got = alloc.alloc(s.R)
                        if got is None:
                            break
                        s.start, s.Rreal = got
                        sumR += s.Rreal
                        sumF += s.F
                    queue.pop(0)
                    s.ctx = L
                    new.append(s)
                    pf += L
            n_dec = len(running)
            if n_dec == 0 and not new:
                raise RuntimeError("deadlock: nothing runnable (check capacity/max_len)")
            dt = sm.time(pf, n_dec, sctx + n_dec) + extra
            now += dt

            fin = []
            for s in running:
                s.ctx += 1
                s.gen += 1
                if s.gen >= s.output:
                    fin.append(s)
            sctx += n_dec
            for s in new:
                s.gen += 1
                sctx += s.ctx
                bisect.insort(running, s, key=_key)
                if s.gen >= s.output:
                    fin.append(s)

            # ---- memory accounting for this iteration (time-weighted)
            if paged:
                allocd = (total_blocks - free_blocks) * B
                reservation, internal = 0, allocd - sctx
            else:
                allocd = sumR
                reservation, internal = sumF - sctx, sumR - sumF
            sets = ("", "sat_") if queue else ("",)
            for p in sets:
                acc[p + "T"] += dt
                acc[p + "actual"] += dt * sctx
                acc[p + "reservation"] += dt * reservation
                acc[p + "internal"] += dt * internal
                acc[p + "free"] += dt * (cap - allocd)
                acc[p + "batch"] += dt * len(running)

            if cfg.debug:
                if paged:
                    assert free_blocks + sum(s.nblocks for s in running) == total_blocks
                    assert all(s.nblocks * B >= s.ctx for s in running)
                else:
                    assert alloc.free_total() + sumR == cap
                assert sctx == sum(s.ctx for s in running)

            if fin:
                fs = set(map(id, fin))
                running = [s for s in running if id(s) not in fs]
                for s in fin:
                    sctx -= s.ctx
                    s.finish = now
                    done.append(s)
                    if paged:
                        free_blocks += s.nblocks
                        s.nblocks = 0
                    else:
                        alloc.release(s.start, s.Rreal)
                        sumR -= s.Rreal
                        sumF -= s.F
        unfinished = list(running) + queue + swapped + list(pending)
        avg_b = acc["batch"] / acc["T"] if acc["T"] else 0.0
        return self._summarize(done, unfinished, now, acc, n_recompute, n_swap, avg_b)

    # ----------------------------------------------------------------- summary
    def _summarize(self, done, unfinished, now, acc, n_recompute, n_swap, avg_batch):
        cfg = self.cfg
        lat = [(s.finish - s.arrival) / s.output for s in done]
        lb = [(now - s.arrival) / s.output for s in unfinished]  # lower bounds
        allv = lat + lb
        out = {
            "policy": cfg.policy,
            "n_finished": len(done),
            "n_unfinished": len(unfinished),
            "norm_latency": sum(allv) / len(allv) if allv else float("nan"),
            "norm_latency_finished_only": sum(lat) / len(lat) if lat else float("nan"),
            "sim_end_s": now,
            "tokens_per_s": sum(s.output for s in done) / now if now > 0 else 0.0,
            "avg_batch": avg_batch,
            "n_recompute": n_recompute,
            "n_swap": n_swap,
            "preempted_seqs": sum(1 for s in done if s.preempts),
        }
        if acc is not None:
            for pfx in ("", "sat_"):
                T = acc[pfx + "T"]
                for k in ("actual", "reservation", "internal", "free"):
                    out[f"{pfx}{k}_frac"] = acc[pfx + k] / T / cfg.capacity if T > 0 else None
        out["config"] = asdict(cfg)
        return out
