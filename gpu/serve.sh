#!/usr/bin/env bash
# Start vLLM's OpenAI-compatible server for OPT-2.7B. Check `vllm serve --help` for your version's flags.
# The startup log prints "GPU KV cache size: N tokens" -> pass N as --capacity to the simulator.
set -euo pipefail
MODEL=${MODEL:-facebook/opt-2.7b}
exec vllm serve "$MODEL" \
  --dtype float16 --max-model-len 2048 --gpu-memory-utilization 0.90 \
  --max-num-seqs 256 --max-num-batched-tokens 8192 \
  --no-enable-prefix-caching --port 8000
