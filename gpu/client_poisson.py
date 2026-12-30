#!/usr/bin/env python3
"""Open-loop Poisson load generator for `vllm serve` (/v1/completions).

  python gpu/client_poisson.py --pool data/sharegpt.jsonl --rate 2 --duration 600 \
      --model facebook/opt-2.7b --out results/vllm_sharegpt_r2.csv

* Prompts are sent as token-id lists; every request is forced to generate exactly
  the dataset's output_len tokens (ignore_eos + max_tokens) and the server's
  reported completion_tokens is checked.
* Latency is measured from the SCHEDULED arrival time, so client lateness counts.
* Metric: normalized latency = (end - arrival) / output_len, averaged over
  requests (paper's metric). After the trace ends we wait --drain seconds; any
  request still running is recorded as unfinished with a LOWER-BOUND latency.
* Only needs aiohttp + stdlib, so it can run outside the vLLM venv.
"""
import argparse
import asyncio
import csv
import json
import random
import time

import aiohttp


def poisson_arrivals(rate, duration, seed):
    rng, t, out = random.Random(seed), 0.0, []
    while True:
        t += rng.expovariate(rate)
        if t > duration:
            return out
        out.append(t)


def load_rows(path, limit=None):
    rows = [json.loads(l) for l in open(path)]
    return rows[:limit] if limit else rows


async def one(session, url, model, rid, arrival, row, t0, extra, res):
    rec = {"rid": rid, "arrival_s": arrival, "prompt_len": row["prompt_len"], "output_len": row["output_len"],
           "end_s": None, "ok": 0, "completion_tokens": None, "err": "unfinished"}
    res[rid] = rec                                   # registered BEFORE waiting, so a request that never
    await asyncio.sleep(max(0.0, t0 + arrival - time.perf_counter()))   # started still counts as unfinished
    payload = {"model": model, "prompt": row["prompt_ids"], "max_tokens": row["output_len"],
               "temperature": 0, "ignore_eos": True, "stream": False, **extra}
    rec["err"] = ""
    try:
        async with session.post(url, json=payload) as r:
            body = await r.json()
            if r.status != 200:
                rec["err"] = f"http {r.status}: {str(body)[:120]}"
            else:
                rec["end_s"] = time.perf_counter() - t0
                rec["ok"] = 1
                rec["completion_tokens"] = body.get("usage", {}).get("completion_tokens")
    except asyncio.CancelledError:
        rec["err"] = "unfinished"
        raise
    except Exception as e:  # noqa
        rec["err"] = repr(e)[:120]


async def run(a):
    rows = load_rows(a.pool)
    rng = random.Random(a.seed + 1)
    arr = poisson_arrivals(a.rate, a.duration, a.seed)
    picks = [rows[rng.randrange(len(rows))] for _ in arr]
    extra = json.loads(a.extra) if a.extra else {}
    url = f"http://{a.host}:{a.port}/v1/completions"
    res = {}
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=None)) as s:
        t0 = time.perf_counter()
        tasks = [asyncio.create_task(one(s, url, a.model, i, t, r, t0, extra, res)) for i, (t, r) in enumerate(zip(arr, picks))]
        done, pending = await asyncio.wait(tasks, timeout=a.duration + a.drain)
        for p in pending:
            p.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        wall = time.perf_counter() - t0
    recs = [res[i] for i in sorted(res)]
    lat_ok = [(r["end_s"] - r["arrival_s"]) / r["output_len"] for r in recs if r["ok"]]
    lat_lb = [(wall - r["arrival_s"]) / r["output_len"] for r in recs if not r["ok"]]
    bad_len = sum(1 for r in recs if r["ok"] and r["completion_tokens"] != r["output_len"])
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()) if recs else ["rid"])
        w.writeheader()
        w.writerows(recs)
    n = len(recs)
    allv = lat_ok + lat_lb
    print(json.dumps({
        "rate": a.rate, "requests": n, "finished": len(lat_ok), "unfinished_or_failed": len(lat_lb),
        "mean_norm_latency_s_per_token": sum(allv) / len(allv) if allv else None,
        "mean_norm_latency_finished_only": sum(lat_ok) / len(lat_ok) if lat_ok else None,
        "output_tokens_per_s": sum(r["output_len"] for r in recs if r["ok"]) / wall,
        "wrong_completion_token_count": bad_len, "wall_s": round(wall, 1)}, indent=1))
    if bad_len:
        print("WARNING: server did not generate exactly output_len tokens for some requests; check ignore_eos support")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--duration", type=float, default=600)
    ap.add_argument("--drain", type=float, default=300, help="seconds to wait after the last arrival")
    ap.add_argument("--model", default="facebook/opt-2.7b")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", default=None, help='JSON merged into the payload, e.g. \'{"n": 2}\'')
    ap.add_argument("--out", required=True)
    asyncio.run(run(ap.parse_args()))
