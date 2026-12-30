import csv

def sustainable(points, thr):
    points = sorted(points)
    if points[0][1] > thr:
        return None
    for (r0, l0), (r1, l1) in zip(points, points[1:]):
        if l1 > thr:
            return r0 + (thr - l0) / (l1 - l0) * (r1 - r0)
    return float("inf")

def show(v):
    if any(x is None for x in v):
        return "below grid"
    if any(x == float("inf") for x in v):
        return "above grid"
    return f"{sum(v)/len(v):.2f} ({min(v):.2f}-{max(v):.2f})"

for w in ["sharegpt", "alpaca"]:
    for thr in (0.1, 0.3, 1.0):
        print(f"\n{w}: highest req/s with mean latency <= {thr} s/token")
        for cap in (4096, 6944, 13888, 27776):
            res = {}
            for s in (0, 1, 2):
                rows = list(csv.DictReader(open(f"results/fine_{cap}_s{s}/fig12_latency_{w}.csv")))
                assert all(int(r["n_unfinished"]) == 0 for r in rows), (cap, s, w)
                for p in ("paged", "orca_oracle", "orca_max"):
                    pts = [(float(r["rate"]), float(r["norm_latency"])) for r in rows if r["policy"] == p]
                    res.setdefault(p, []).append(sustainable(pts, thr))
            print(f"  {cap:6d}  " + " | ".join(f"{p}: {show(v)}" for p, v in res.items()))
