"""Memory-sharing accounting (paper Fig. 15). Pure accounting, no scheduling.

Parallel sampling: n samples of one prompt share the prompt's FULL blocks; each
sample owns its generated blocks plus a private copy of the partially filled
last prompt block (copy-on-write). Savings are block-steps weighted:
    1 - shared_block_steps / unshared_block_steps
"""
import random

import numpy as np


def _blocksteps(P, O, B):
    """sum_{t=1..O} ceil((P+t)/B) : blocks held by one sample over its life."""
    t = np.arange(1, O + 1)
    return int(np.sum(-(-(P + t) // B)))


def parallel_sampling_savings(pool, n, B=16, num_requests=2000, seed=0):
    rng = random.Random(seed)
    unshared = shared = 0
    for _ in range(num_requests):
        P, _o = pool[rng.randrange(len(pool))]
        outs = [pool[rng.randrange(len(pool))][1] for _ in range(n)]  # per-sample lengths
        full = P // B
        for O in outs:
            bs = _blocksteps(P, O, B)
            unshared += bs
            shared += bs - full * O          # each sample drops its own copy of shared full blocks
        shared += full * max(outs)           # ...and the shared copy lives until the last sample ends
    return 1.0 - shared / unshared


def beam_savings_from_lineage(parents, prompt_len, B=16):
    """Savings for beam search from a REAL parent-pointer trace.

    parents[t][j] = index (0..k-1) of the beam at step t-1 that beam j at step t
    extends (t = 1..T). All k beams exist at every step. Two beams share a
    physical block iff their token histories are identical within that block.
    Returns (shared_block_steps, unshared_block_steps, savings).
    """
    T = len(parents)
    k = len(parents[0])
    # node id of beam j at generation step t = (t, j); ancestry via parents
    # anc[t][j][s] = beam index at step s that beam j (at step t) descends from
    anc = []
    for t in range(1, T + 1):
        row = []
        for j in range(k):
            chain = [0] * (t + 1)
            cur = j
            for s in range(t, 0, -1):
                chain[s] = cur
                cur = parents[s - 1][cur]
            chain[0] = 0                      # step 0 == the shared prompt
            row.append(chain)
        anc.append(row)
    shared = unshared = 0
    for t in range(1, T + 1):
        length = prompt_len + t
        nblocks = -(-length // B)
        unshared += k * nblocks
        for b in range(nblocks):
            last_pos = min((b + 1) * B, length) - 1      # token position (0-based)
            step = last_pos - prompt_len + 1             # generation step of that token
            if step <= 0:
                shared += 1                              # fully inside the prompt
            else:
                shared += len({anc[t - 1][j][step] for j in range(k)})
    return shared, unshared, 1.0 - shared / unshared
