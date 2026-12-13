"""The learned part: hashed character n-grams of a hostname into a
logistic regression, the same family as phishing-url-edge, with a
configurable number of int8 weights so its size is part of the budget."""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

import hashlib


def slots(host: str, buckets: int) -> list[int]:
    padded = "^" + host + "$"
    grams = {padded[i:i + n] for n in (2, 3, 4) for i in range(len(padded) - n + 1)}
    grams.add("tld=" + host.rsplit(".", 1)[-1])
    return sorted({int.from_bytes(hashlib.blake2b(g.encode(), digest_size=4).digest(), "little")
                   % buckets for g in grams})


def matrix(hosts: list[str], buckets: int) -> csr_matrix:
    rows = [slots(h, buckets) for h in hosts]
    indptr = np.cumsum([0] + [len(r) for r in rows])
    indices = np.fromiter((i for r in rows for i in r), dtype=np.int32)
    return csr_matrix((np.ones(len(indices), dtype=np.float32), indices, indptr),
                      shape=(len(rows), buckets))


class HostModel:
    def __init__(self, buckets: int, seed: int = 0):
        self.buckets = buckets
        self.seed = seed

    def fit(self, keys: list[str], others: list[str]) -> "HostModel":
        X = matrix(keys + others, self.buckets)
        y = np.r_[np.ones(len(keys)), np.zeros(len(others))]
        lr = LogisticRegression(max_iter=2000).fit(X, y)
        w = lr.coef_[0]
        self.scale = float(np.abs(w).max() / 127)
        self.w = np.clip(np.round(w / self.scale), -127, 127).astype(np.int8)
        self.b = float(lr.intercept_[0])
        return self

    def scores(self, hosts: list[str]) -> np.ndarray:
        z = matrix(hosts, self.buckets) @ (self.w.astype(np.float64) * self.scale) + self.b
        return 1 / (1 + np.exp(-z))

    @property
    def size_bytes(self) -> float:
        return self.buckets + 8  # int8 weights plus bias and scale
