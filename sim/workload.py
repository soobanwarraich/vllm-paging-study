"""Request traces: (prompt_len, output_len) pools + Poisson arrivals."""
import json
import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Req:
    rid: int
    arrival: float
    prompt: int
    output: int


# Synthetic FALLBACK only (dev/tests/pipeline demo). Means are my recollection of
# the paper's Fig. 11 (consistent with its stated 8.4x / 5.8x ShareGPT-vs-Alpaca
# ratios); sigma is an arbitrary lognormal spread. Real runs must use the real
# datasets prepared by prep_workloads.py.
SYNTH = {
    "synthetic-sharegpt": (161.0, 338.0, 1.0),
    "synthetic-alpaca": (19.3, 58.5, 0.9),
}


def _lognormal_int(rng, mean, sigma):
    mu = math.log(mean) - sigma * sigma / 2
    return max(1, int(round(rng.lognormvariate(mu, sigma))))


def synthetic_pool(kind, n, seed, max_len=2048):
    pm, om, sg = SYNTH[kind]
    rng = random.Random(seed)
    pool = []
    while len(pool) < n:
        p, o = _lognormal_int(rng, pm, sg), _lognormal_int(rng, om, sg)
        if p + o <= max_len:
            pool.append((p, o))
    return pool


def load_pool(path, max_len=2048):
    """JSONL with prompt_len/output_len (prep_workloads.py output also has prompt_ids)."""
    pool = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            p, o = int(d["prompt_len"]), int(d["output_len"])
            if p >= 1 and o >= 1 and p + o <= max_len:
                pool.append((p, o))
    if not pool:
        raise ValueError(f"no usable rows in {path}")
    return pool


def get_pool(spec, n=20000, seed=0, max_len=2048):
    """spec: 'synthetic-sharegpt' | 'synthetic-alpaca' | path to .jsonl.
    Returns (pool, provenance_dict)."""
    if spec in SYNTH:
        return synthetic_pool(spec, n, seed, max_len), {"workload": spec, "synthetic": True}
    return load_pool(spec, max_len), {"workload": spec, "synthetic": False}


def poisson_arrivals(rate, duration, seed):
    rng = random.Random(seed)
    t, out = 0.0, []
    while True:
        t += rng.expovariate(rate)
        if t > duration:
            return out
        out.append(t)


def make_trace(pool, rate, duration, seed):
    rng = random.Random(seed + 1)
    arr = poisson_arrivals(rate, duration, seed)
    return [Req(i, a, *pool[rng.randrange(len(pool))]) for i, a in enumerate(arr)]
