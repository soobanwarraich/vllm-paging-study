import csv
for w in ["sharegpt", "alpaca"]:
    print(f"\n{w}: latency divided by paged, mean (min-max) over seeds")
    for cap in (4096, 6944, 13888, 27776):
        runs, unfinished = [], 0
        for s in (0, 1, 2):
            d = {}
            for r in csv.DictReader(open(f"results/sim_{cap}_s{s}/fig12_latency_{w}.csv")):
                d[r["policy"], float(r["rate"])] = float(r["norm_latency"])
                unfinished += int(r["n_unfinished"])
            runs.append(d)
        print(f"capacity {cap}, unfinished = {unfinished}")
        for p in ("orca_oracle", "orca_max"):
            out = []
            for rate in (1, 2, 4, 8):
                v = [d[p, rate] / d["paged", rate] for d in runs]
                out.append(f"r{rate}: {sum(v)/len(v):.1f} ({min(v):.1f}-{max(v):.1f})")
            print(f"  {p:12s}" + "  ".join(out))
