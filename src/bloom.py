"""A classic Bloom filter, sized for a target false-positive rate."""

import hashlib
import math

import numpy as np


def optimal(n: int, fpr: float) -> tuple[int, int]:
    """Bits and hash count for n keys at the given false-positive rate."""
    if n == 0:
        return 0, 0
    m = math.ceil(-n * math.log(fpr) / math.log(2) ** 2)
    k = max(1, round(m / n * math.log(2)))
    return m, k


class BloomFilter:
    def __init__(self, n: int, fpr: float):
        self.m, self.k = optimal(n, fpr)
        self.bits = np.zeros(max(self.m, 1), dtype=bool)

    def _positions(self, key: str) -> list[int]:
        # Double hashing (Kirsch & Mitzenmacher, 2006): k positions from two hashes.
        digest = hashlib.blake2b(key.encode(), digest_size=16).digest()
        a = int.from_bytes(digest[:8], "little")
        b = int.from_bytes(digest[8:], "little") | 1
        return [(a + i * b) % self.m for i in range(self.k)]

    def add(self, key: str) -> None:
        if self.m:
            self.bits[self._positions(key)] = True

    def __contains__(self, key: str) -> bool:
        return bool(self.m) and bool(self.bits[self._positions(key)].all())

    @property
    def size_bytes(self) -> float:
        return self.m / 8
