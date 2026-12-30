"""Compare REAL vLLM client results against the simulator's `paged` policy on the SAME trace.

  python -m sim.validate --csv results/vllm_sharegpt_r2.csv results/vllm_sharegpt_r4.csv \
      --step-model results/step_model.json --capacity <KV tokens from vLLM's log>

The client CSV stores each request's scheduled arrival and lengths, so the
simulator replays exactly the same requests. Prints real vs simulated mean
normalized latency per file. Rule of thumb (mine, not the paper's): if the
error is large (>~25%) don't trust the emulated Orca baselines yet - recalibrate
or investigate (scheduler differences, CPU overhead, chunked prefill).
"""
import argparse
import csv
import json

from .engine import EngineConfig, Simulator, StepModel
from .workload import Req


def load_trace(path):
    reqs, real = [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            reqs.append(Req(int(r["rid"]), float(r["arrival_s"]), int(r["prompt_len"]), int(r["output_len"])))
            real.append(r)
    return reqs, real


def real_norm_latency(real):
    ends = [r for r in real if r["ok"] == "1"]
    wall = max(float(r["end_s"]) for r in ends)
    v = [(float(r["end_s"]) - float(r["arrival_s"])) / int(r["output_len"]) for r in ends]
    v += [(wall - float(r["arrival_s"])) / int(r["output_len"]) for r in real if r["ok"] != "1"]
    return sum(v) / len(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--step-model", required=True)
    ap.add_argument("--capacity", type=int, required=True)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-seqs", type=int, default=256)
    ap.add_argument("--max-batched", type=int, default=8192)
    ap.add_argument("--policy", default="paged")
    ap.add_argument("--tolerance", type=float, default=0.25)
    a = ap.parse_args()
    failed = False
    sm = StepModel(**json.load(open(a.step_model)))
    print(f"{'file':40s} {'real s/tok':>10s} {'sim s/tok':>10s} {'rel.err':>8s}")
    for path in a.csv:
        reqs, real = load_trace(path)
        horizon = max(r.arrival for r in reqs) * 3 + 600
        cfg = EngineConfig(policy=a.policy, capacity=a.capacity, block_size=a.block_size,
                           max_seqs=a.max_seqs, max_batched_tokens=a.max_batched)
        s = Simulator(cfg, sm).run(reqs, horizon)["norm_latency"]
        r = real_norm_latency(real)
        print(f"{path:40s} {r:10.4f} {s:10.4f} {(s - r) / r:+8.1%} {'PASS' if abs(s - r) / r <= a.tolerance else 'FAIL'}")
        failed |= abs(s - r) / r > a.tolerance

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
