#!/usr/bin/env python3
"""Fit the simulator's step-time model to REAL vLLM runs on your GPU.

  python gpu/calibrate_step_time.py --model facebook/opt-2.7b --out results/step_model.json

Model:  t_iter = t0 + c_prefill*prefill_tokens + c_decode*n_decode_seqs + c_kv*sum(context)
For each (N sequences, prompt length L) we time offline `llm.generate` with
  max_tokens=1        -> one prefill step      (fits c_prefill)
  max_tokens=1+G      -> prefill + G decode steps; (t_G - t_1)/G = mean decode step (fits t0,c_decode,c_kv)
Grid points are skipped if they would exceed the KV cache (preemption would
contaminate the fit) or one prefill batch (chunking adds extra steps).
These timings INCLUDE vLLM's CPU scheduling overhead, which is what we want.

UNTESTED against a GPU when written: check the printed R^2/residuals before using.
Writes step_model.json (StepModel fields only) and step_model_fit.json (diagnostics).
"""
import argparse
import json
import random
import statistics
import time

import numpy as np


def fit_step_model(rows):
    """rows: dicts with n, L, t_prefill, t_decode_step, sum_ctx -> (StepModel fields, diagnostics)."""
    X = np.array([[1.0, r["n"], r["sum_ctx"]] for r in rows])
    y = np.array([r["t_decode_step"] for r in rows])
    (t0, cd, ckv), *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ np.array([t0, cd, ckv])
    r2_dec = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    n = np.array([r["n"] for r in rows], float)
    tok = np.array([r["n"] * r["L"] for r in rows], float)
    tp = np.array([r["t_prefill"] for r in rows])
    cp = float(np.sum(tok * (tp - (t0 + cd * n))) / np.sum(tok * tok))   # through the origin
    predp = t0 + cd * n + cp * tok
    r2_pre = 1 - np.sum((tp - predp) ** 2) / np.sum((tp - tp.mean()) ** 2)
    model = {"t0": float(t0), "c_prefill": cp, "c_decode": float(cd), "c_kv": float(ckv), "calibrated": True}
    diag = {"R2_decode": float(r2_dec), "R2_prefill": float(r2_pre),
            "max_rel_err_decode": float(np.max(np.abs(pred - y) / y)),
            "max_rel_err_prefill": float(np.max(np.abs(predp - tp) / tp))}
    return model, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/opt-2.7b")
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--kv-cap", type=int, default=0, help="KV tokens (from vLLM log); 0 = use the engine's value if readable else 12000")
    ap.add_argument("--max-batched", type=int, default=8192)
    ap.add_argument("--G", type=int, default=48)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="results/step_model.json")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, dtype="float16", max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              enable_prefix_caching=False, max_num_batched_tokens=a.max_batched, max_num_seqs=256, seed=0)
    kv_cap = a.kv_cap or 12000
    rng = random.Random(0)

    def timed(n, L, max_tokens):
        prompts = [{"prompt_token_ids": [rng.randint(1000, 30000) for _ in range(L)]} for _ in range(n)]
        sp = SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=True)
        t = time.perf_counter()
        llm.generate(prompts, sp, use_tqdm=False)
        return time.perf_counter() - t

    timed(4, 64, 8)  # warm-up (CUDA graphs, kernels)
    grid = [(n, L) for n in (1, 2, 4, 8, 16, 32, 48) for L in (32, 128, 512, 1024, 1536)
            if n * L <= a.max_batched and n * (L + a.G + 1) <= kv_cap]
    rows = []
    for n, L in grid:
        t1 = statistics.median(timed(n, L, 1) for _ in range(a.reps))
        tg = statistics.median(timed(n, L, 1 + a.G) for _ in range(a.reps))
        dec = (tg - t1) / a.G
        ctx = n * (L + 1 + a.G / 2)          # mean total context during the decode steps
        rows.append({"n": n, "L": L, "t_prefill": t1, "t_decode_step": dec, "sum_ctx": ctx})
        print(f"N={n:3d} L={L:5d}  prefill={t1*1e3:8.1f} ms  decode_step={dec*1e3:7.2f} ms", flush=True)

    model, diag = fit_step_model(rows)
    json.dump(model, open(a.out, "w"), indent=1)
    diag.update({"points": rows, "kv_cap_used": kv_cap, "model": a.model})
    json.dump(diag, open(a.out.replace(".json", "_fit.json"), "w"), indent=1)
    print(json.dumps(model, indent=1))
    print({k: round(v, 4) for k, v in diag.items() if k.startswith(("R2", "max_rel"))})
    if min(model["t0"], model["c_decode"], model["c_kv"], model["c_prefill"]) < 0:
        print("WARNING: a fitted coefficient is negative -> the linear model does not describe this data; inspect the points.")


if __name__ == "__main__":
    main()
