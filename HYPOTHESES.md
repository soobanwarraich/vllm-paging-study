# Hypotheses
Saved 24 Dec 2026 09:55, after paged validation and after capped results at rates 1, 2, 4 were seen. Capped rate 8 was still running.

- H1: The advantage of paged allocation grows as KV capacity per request shrinks.
- H2: The advantage shrinks with grouped-query attention.
- H3: The advantage shrinks when requests are uniformly long.
- H4: Mid-range block sizes perform within noise of each other.
- H5: The simulator's paged policy matches real vLLM within tolerance.
