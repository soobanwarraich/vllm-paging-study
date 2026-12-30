<!-- GENERATED-BY-UPLOAD-SCRIPT -->
# When does paged KV-cache management pay off on a 12 GB GPU?

A small-scale study of PagedAttention (vLLM) on one consumer GPU: real runs, plus a simulator calibrated on the same card and checked against them.

> This is **not** a full reproduction of the [vLLM paper](https://arxiv.org/abs/2309.06180). It studies one idea from it at small scale. It is not peer reviewed.

## Key results

**Measured** (RTX 4070 SUPER, OPT-2.7B, ShareGPT, 13,888-token KV cache, 240 s of arrivals, one seed). Mean normalized latency in seconds per output token, lower is better:

| Requests per second | Paged | Capped (6 requests) | Capped / paged |
| --- | --- | --- | --- |
| 2 | 0.0154 | 0.467 | about 30x |
| 4 | 0.0881 | 2.256 | about 26x |
| 8 | 0.998 | 5.259 | about 5x |

Paged output reached 1,307 tokens/s; capped levelled off near 427. Both setups are overloaded at rate 8, so that latency depends on run length.

**Simulator check:** 7 gate runs within 4% on mean latency (limit set beforehand: 25%). Preemption counts did **not** match (585 simulated against at least 1,026 real at rate 4).

**Simulated** (3 seeds, 600 s): highest request rate with mean latency of at most 1.0 s/token, ShareGPT:

| KV capacity (tokens) | Paged | Knows output length | Capped | Paged / capped |
| --- | --- | --- | --- | --- |
| 4,096 | 2.47 | 1.43 | 0.63 | 3.9x |
| 6,944 | 3.63 | 2.34 | 0.93 | 3.9x |
| 13,888 | 5.42 | 3.96 | 1.68 | 3.2x |
| 27,776 | 7.31 | 5.88 | 3.17 | 2.3x |

By this measure the advantage over capping grows as the cache shrinks, then levels off. Latency **ratios** at fixed request rates behave differently: they rise and then fall. The 1.0 limit (and 0.1 and 0.3, which agree in direction) was chosen after latency results had been seen.

## How it works

```mermaid
flowchart LR
  D[ShareGPT / Alpaca lengths] --> C[Poisson load client]
  C --> V[vLLM server: paged or capped]
  V --> R[Measured latency]
  G[GPU step timings] --> M[Step-time model]
  M --> S[Simulator: 5 policies]
  R --> K{Validation: within 25%?}
  S --> K
  K --> X[Cache-size and request-rate sweeps]
```

| Policy | Memory per request | Status |
| --- | --- | --- |
| Paged | 64-token blocks on demand | real and simulated |
| Capped (`orca_max`) | the 2,048-token maximum | real and simulated |
| Knows output length (`orca_oracle`) | prompt plus true output | emulated only |
| Power of two (`orca_pow2`) | that size rounded up | emulated only |
| Static batching (`static_max`) | 2,048, batch waits for the longest | emulated only |

"Capped" is vLLM limited with `--max-num-seqs 6`. It stands in for contiguous reservation; it is **not** Orca.

Step-time model, fitted on 26 points: `11.9 ms + 0.078 ms x prefill tokens + 0.065 ms x running requests + 0.72 us x context tokens`.

## Repository layout

| File | What it does |
| --- | --- |
| `gpu/serve.sh` | starts the vLLM server |
| `gpu/client_poisson.py` | Poisson load client, writes per-request CSV |
| `prep_workloads.py` | builds the request pools |
| `gpu/calibrate_step_time.py` | fits the step-time model |
| `sim/engine.py` | simulator: scheduling and memory allocation |
| `sim/validate_policy.py` | replays a real run and reports the error |
| `sim/run_study.py` | policy, cache-size and request-rate sweeps |
| `results/capacity_summary.py` | summarises the cache-size sweep |
| `results/sustain_summary.py` | highest request rate within a latency limit |
| `HYPOTHESES.md` | hypotheses (written after the first results had been seen) |

## Setup

Tested with Ubuntu, Python 3.12, vLLM 0.35.0, PyTorch 2.14.0 and a 12 GB NVIDIA GPU.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ulimit -n 65535   # in the client terminal; the default 1,024 drops requests at high load
```

The datasets are **not** included. Download ShareGPT and Alpaca from their publishers, check their licences, and build `data/sharegpt.jsonl` and `data/alpaca.jsonl` with `prep_workloads.py`.

## Reproduce the runs

**1. Server** (terminal 1). Paged uses `gpu/serve.sh`. Capped:

```bash
vllm serve facebook/opt-2.7b --dtype float16 --max-model-len 2048 \
  --gpu-memory-utilization 0.90 --max-num-seqs 6 --max-num-batched-tokens 8192 \
  --kv-cache-memory 4550819840 --no-enable-prefix-caching --port 8000
```

Check the log line `GPU KV cache size`. Both setups must report the same number (13,888 here). If the paged server reports another, add the same `--kv-cache-memory` flag to it.

**2. Load** (terminal 2):

```bash
python gpu/client_poisson.py --pool data/sharegpt.jsonl --rate 2 --duration 240 --out results/val_sharegpt_r2.csv
```

**3. Simulated sweep** (no GPU needed):

```bash
for c in 4096 6944 13888 27776; do for s in 0 1 2; do
  python -m sim.run_study --workload data/sharegpt.jsonl --second-workload data/alpaca.jsonl \
    --step-model results/step_model.json --capacity $c --duration 600 \
    --rates 0.25,0.5,0.75,1,1.5,2,2.5,3,3.5,4,5,6,7,8,10,12,16 \
    --only latency --seed $s --out results/fine_${c}_s$s
done; done
python results/sustain_summary.py
```

## Limitations

- One GPU, one model, one dataset for the real runs, and one seed per real run.
- No full-length paged run at 1 request per second.
- The simulator was validated only for paged and capped, at 13,888 tokens, with 240 s runs.
- Other policies are emulated, and results at other cache sizes are simulated.
- Block size, preemption mode, cache precision and grouped-query attention are not studied.

## Acknowledgements and reference

Parts of the code and text were prepared with help from an AI assistant.

Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)

**Author:** Sooban, BS Computer Science, Beaconhouse National University.
