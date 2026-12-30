"""Contiguous KV-cache allocators used by the Orca-style baselines.

Sizes are in KV *token slots*. Both allocators are exact (no hidden slack):
external fragmentation emerges from the free-list shape, not from a formula.
"""
import bisect


class FirstFit:
    """First-fit free list with coalescing. No rounding of request sizes."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.free = [(0, capacity)]  # sorted (start, size)

    def alloc(self, size):
        for i, (st, sz) in enumerate(self.free):
            if sz >= size:
                if sz == size:
                    del self.free[i]
                else:
                    self.free[i] = (st + size, sz - size)
                return st, size
        return None

    def release(self, start, size):
        i = bisect.bisect_left(self.free, (start, 0))
        self.free.insert(i, (start, size))
        if i + 1 < len(self.free) and sum(self.free[i]) == self.free[i + 1][0]:
            self.free[i] = (self.free[i][0], self.free[i][1] + self.free[i + 1][1])
            del self.free[i + 1]
        if i > 0 and sum(self.free[i - 1]) == self.free[i][0]:
            self.free[i - 1] = (self.free[i - 1][0], self.free[i - 1][1] + self.free[i][1])
            del self.free[i]

    def free_total(self):
        return sum(sz for _, sz in self.free)

    def largest_free(self):
        return max((sz for _, sz in self.free), default=0)


class Buddy:
    """Binary buddy allocator (what the paper says its Orca reimplementation uses).
    Request sizes are rounded UP to a power of two, which adds internal waste."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.maxo = capacity.bit_length() - 1
        self.fl = [set() for _ in range(self.maxo + 1)]
        pos = 0
        for o in range(self.maxo, -1, -1):
            if (capacity >> o) & 1:
                self.fl[o].add(pos)
                pos += 1 << o

    def alloc(self, size):
        k = max(0, (size - 1).bit_length())
        if k > self.maxo:
            return None
        j = k
        while j <= self.maxo and not self.fl[j]:
            j += 1
        if j > self.maxo:
            return None
        st = min(self.fl[j])
        self.fl[j].remove(st)
        while j > k:
            j -= 1
            self.fl[j].add(st + (1 << j))
        return st, 1 << k

    def release(self, start, size):
        k = size.bit_length() - 1
        while k < self.maxo:
            b = start ^ (1 << k)
            if b in self.fl[k]:
                self.fl[k].remove(b)
                start = min(start, b)
                k += 1
            else:
                break
        self.fl[k].add(start)

    def free_total(self):
        return sum(len(s) << o for o, s in enumerate(self.fl))

    def largest_free(self):
        for o in range(self.maxo, -1, -1):
            if self.fl[o]:
                return 1 << o
        return 0
