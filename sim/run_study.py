"""CLI: python -m sim.run_experiments --workload <spec> --out results/sim [...]

<spec> = synthetic-sharegpt | synthetic-alpaca | path/to/pool.jsonl
Use --step-model results/step_model.json (from gpu/calibrate_step_time.py) once calibrated.
"""
import argparse
import csv
import json
import os

from . import experiments as E, plots as P
from .engine import StepModel
from .workload import get_pool


def write_csv(path, rows, drop=("config",)):
    keys = [k for k in rows[0] if k not in drop]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="synthetic-sharegpt")
    ap.add_argument("--second-workload", default="synthetic-alpaca", help="for sharing / comparison")
    ap.add_argument("--out", default="results/sim")
    ap.add_argument("--capacity", type=int, default=14000, help="KV slots; read from vLLM's startup log")
    ap.add_argument("--duration", type=float, default=600.0, help="trace length in seconds")
    ap.add_argument("--rates", default="0.5,1,2,3,4,6,8")
    ap.add_argument("--fixed-rate", type=float, default=4.0, help="rate for waste / batch / block experiments")
    ap.add_argument("--threshold", type=float, default=1.0, help="s/token for 'sustainable' (ASSUMED, see PLAN.md)")
    ap.add_argument("--step-model", default=None)
    ap.add_argument("--allocator", default="firstfit", choices=["firstfit", "buddy"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--drain", type=float, default=100.0)
    ap.add_argument("--only", default="all", help="comma list: waste,latency,batch,sharing,blocks,swap")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    sm = StepModel(**json.load(open(a.step_model))) if a.step_model else StepModel()
    pool, prov = get_pool(a.workload, seed=a.seed)
    pool2, prov2 = get_pool(a.second_workload, seed=a.seed)
    prov = {**prov, "step_model_calibrated": bool(sm.calibrated), "synthetic": prov["synthetic"] or prov2["synthetic"]}
    json.dump({"provenance": prov, "step_model": sm.__dict__, "args": vars(a)}, open(f"{a.out}/provenance.json", "w"), indent=1)
    want = set(a.only.split(",")) if a.only != "all" else {"waste", "latency", "batch", "sharing", "blocks", "swap"}
    kw = dict(capacity=a.capacity, allocator=a.allocator)
    bkw = dict(kw, block_size=a.block_size, drain=a.drain)
    rates = [float(x) for x in a.rates.split(",")]
    tag = os.path.basename(a.workload).replace(".jsonl", "")

    if "waste" in want:                                   # paper Fig. 2
        rows = E.waste_breakdown(pool, a.fixed_rate, a.duration, a.seed, sm, **bkw)
        write_csv(f"{a.out}/fig2_waste_{tag}.csv", rows)
        P.waste(rows, f"Fig 2 analogue: KV-cache use ({tag}, {a.fixed_rate:g} req/s)", f"{a.out}/fig2_waste_{tag}.png", prov)
    if want & {"latency", "batch"}:                       # paper Fig. 12 / 13
        for name, pl in ((a.workload, pool), (a.second_workload, pool2)):
            t = os.path.basename(name).replace(".jsonl", "")
            rows = E.latency_vs_rate(pl, E.ORDER, rates, a.duration, a.seed, sm, **bkw)
            write_csv(f"{a.out}/fig12_latency_{t}.csv", rows)
            P.latency_vs_rate(rows, a.threshold, f"Fig 12 analogue: {t}", f"{a.out}/fig12_latency_{t}.png", prov)
            sus = {p: E.sustainable_rate(rows, p, a.threshold) for p in E.ORDER}
            json.dump({p: {"rate": r, "flag": f} for p, (r, f) in sus.items()}, open(f"{a.out}/sustainable_{t}.json", "w"), indent=1)
            if "batch" in want:
                brs = [r for r in rows if abs(r["rate"] - min(rates, key=lambda x: abs(x - a.fixed_rate))) < 1e-9]
                P.bars(brs, "avg_batch", f"Fig 13 analogue: batched requests ({t})", "avg. running requests", f"{a.out}/fig13_batch_{t}.png", prov)
    if "sharing" in want:                                 # paper Fig. 15 (parallel sampling only)
        rows = E.sharing_rows({os.path.basename(a.workload): pool, os.path.basename(a.second_workload): pool2})
        write_csv(f"{a.out}/fig15_sharing.csv", rows)
        P.sharing(rows, "Fig 15 analogue: parallel-sampling memory saving (accounting)", f"{a.out}/fig15_sharing.png", prov)
    if "blocks" in want:                                  # paper Fig. 18b analogue
        rows = E.block_sweep(pool, a.fixed_rate, a.duration, a.seed, sm, **kw)
        write_csv(f"{a.out}/fig18_blocksize_{tag}.csv", rows)
        P.block_sweep(rows, f"Fig 18 analogue: block size ({tag})", f"{a.out}/fig18_blocksize_{tag}.png", prov)
    if "swap" in want:                                    # paper Fig. 19 analogue
        micro, e2e = E.swap_vs_recompute(pool, a.fixed_rate * 2, a.duration, a.seed, sm, **kw)
        write_csv(f"{a.out}/fig19a_swap_micro.csv", micro)
        write_csv(f"{a.out}/fig19b_swap_e2e.csv", e2e)
        P.swap_recompute(micro, e2e, "Fig 19 analogue: swap vs recompute", f"{a.out}/fig19_swap_vs_recompute.png", prov)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
