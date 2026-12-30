# Reproducing "Efficient Memory Management for LLM Serving with PagedAttention" (SOSP '23) on one RTX 4070 Super

## 1. What "completely" can and cannot mean here

A literal reproduction is impossible, and the project, the README and your letter must say so:

| Paper element | Why not literal | What this project does instead |
|---|---|---|
| OPT-13B / 66B / 175B, LLaMA-13B on A100s | 12 GB card, one GPU | **OPT-2.7B** on the 4070 Super (KV ~320 KB/token, ~13-16k tokens fit: the same *memory-bound* regime) |
| Orca baselines | Orca is not public; the paper's authors *re-implemented* it | **Emulated in the simulator** (Orca-Max / Pow2 / Oracle), labelled "simulated" everywhere |
| FasterTransformer baseline | archived, request-level batching | **Emulated** as static batching (`static_max`, `static_oracle`) |
| Multi-GPU runs (66B, 175B) | one GPU | not attempted |

So the claim you can make is: *the paper's memory-management claims, reproduced structurally at small scale, with real vLLM runs and a simulator validated against vLLM for the baselines that cannot be run.* Not "I reproduced the paper".

## 2. Paper experiment -> this project

Facts below come from the paper text (ar5iv HTML); Section 7 numbers were read from the final part of it.

| Paper | Claim being tested | Here | Real / simulated | Status |
|---|---|---|---|---|
| Fig 2 | existing systems use only 20.4-38.2% of KV memory for token states | `waste` experiment: token states / reservation / internal / free | simulated (policies) | **built, runs** |
| Fig 12 | vLLM sustains higher request rate at equal normalized latency (ShareGPT, Alpaca) | `latency` sweep; **real vLLM** via `gpu/client_poisson.py` | vLLM real; Orca/FT simulated | sim built; real = Phase 2 |
| Fig 13 | vLLM batches more requests | avg batch (sim); `vllm:num_requests_running` from `/metrics` (real) | both | sim built; real = Phase 2 |
| Fig 15 | sharing saves memory (parallel sampling 6.1-30.5%, beam 37.6-66.3%) | parallel sampling: block accounting. Beam: `beam_savings_from_lineage` needs a **real** parent-pointer trace | accounting | sampling built; **beam deferred** |
| Fig 14 / 16 | throughput with sampling/beam; shared-prefix (1-shot/5-shot WMT) | client supports `--extra '{"n":2}'` | real | deferred (Phase 4) |
| Fig 17 | chatbot workload (prompt tail 1024 + up to 1024 generated) | filter the ShareGPT pool, rerun client | real | deferred (Phase 4, cheap) |
| Sec 7.1 | paged attention kernel is 20-26% slower than FasterTransformer's (an operator-level cost vs end-to-end win) | stretch: your own paged vs contiguous decode-attention kernel, tie-in to the kernels project | real | stretch |
| Fig 18b | block sizes 16-128 best on ShareGPT; 16-32 on Alpaca (default 16) | `blocks` sweep (sim, 1..256); real vLLM at the sizes it allows | sim + partial real | sim built |
| Fig 19 | recompute vs swap; recompute <= 20% of swap latency; comparable at 16-64 | `swap` experiment is a **model**: result depends on the assumed copy overhead (`swap_block_overhead`, a PRIOR) | modelled | built; real needs a V0-era vLLM, because V1 removed swapping |

## 3. Method

* **Real:** `vllm serve` + Poisson client, forced output lengths (`ignore_eos`), metric = mean(end-to-end latency / output length), from scheduled arrival.
* **Simulator** (`sim/`): iteration-level scheduler, identical for all policies; only memory handling differs. Step time = `t0 + c_p*prefill_tokens + c_d*decode_seqs + c_kv*sum(context)`, **calibrated** on your GPU by `gpu/calibrate_step_time.py`.
* **Trust gate:** `python -m sim.validate` replays the real client traces through the simulator's `paged` policy. Only if real and simulated latency agree do the Orca/static results mean anything. If they do not agree, say so; do not report the baselines.
* Orca emulation details: contiguous reservation per request (Max = 2048; Pow2 = prompt + nextpow2(output); Oracle = prompt + output), **first-fit** allocator by default (the paper used buddy; first-fit wastes less, so it is the conservative choice for the baseline; `--allocator buddy` available). No preemption, FCFS.

## 4. Honest limits (write these in the README of your repo)

1. The step-time model is linear; real kernels are not. The validation error tells you how much that matters.
2. vLLM's current engine mixes prefill and decode and uses chunked prefill; the paper's did not. The simulator uses unchunked prefill. Differences show up in `sim.validate`.
3. The "sustainable rate" latency threshold is **assumed** (default 1 s/token). I could not verify the paper's threshold from the text I read. Report it as your own choice.
4. ShareGPT/Alpaca here are tokenised with the OPT tokenizer and filtered by my recollection of vLLM's benchmark convention; length ratios will not exactly match the paper's.
5. Fig 19 (swap vs recompute) and the beam-search sharing numbers are not measurements unless you do the extra real work listed.
6. Synthetic workloads in `demo_synthetic/` only prove the pipeline works. Their plots carry a red banner on purpose. Never cite them.

## 5. Schedule (you get the GPU first)

| Phase | When | Do | Done when |
|---|---|---|---|
| 0 Setup | GPU day 1 | env, `prep_workloads.py`, start `gpu/serve.sh`, note "GPU KV cache size: N tokens" | server answers; pools exist; N recorded |
| 1 Calibrate + validate | day 1-2 | `calibrate_step_time.py` (R^2 >~ 0.95?); 3 client runs (low/mid/high rate) -> `sim.validate` | error reported honestly, whatever it is |
| 2 Core real runs | day 2-4 | client sweep for ShareGPT and Alpaca across rates; scrape running-requests | `fig12` real curve + sustained rate |
| 3 Simulated baselines | day 4-5 | `python -m sim.run_experiments --workload data/sharegpt.jsonl --second-workload data/alpaca.jsonl --step-model results/step_model.json --capacity N` | figs 2/12/13/15/18/19 with banner gone |
| 4 Extras | day 5-6 | chatbot workload; `n=2,4,6` real throughput; beam lineage if time; block size 8/32 real | each listed or dropped |
| 5 Write-up | day 7 | README + results table; then the letter | numbers in the letter match the tables |

If time runs out: finish Phases 0-3. Drop Phase 4 items rather than describing them vaguely.

## 6. What may go into the letter (only after the gate in section 3 passes)

> "I reproduced, at small scale, the PagedAttention paper's memory-management analysis on a single 12 GB GPU with OPT-2.7B: real vLLM runs plus a simulator, validated against vLLM, for the baselines that cannot be run. [Result + number + what it taught you.]"

Do not write: "reproduced the paper", "implemented Orca/FasterTransformer", the paper's 2-4x as yours, or any figure you did not measure/compute. Name the limits in one sentence.
