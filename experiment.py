"""Classic vs learned Bloom filter for "is this hostname a known phishing
host?" (Kraska et al., 2018, "The Case for Learned Index Structures").

    python scripts/download.py && python experiment.py

A learned Bloom filter puts a classifier in front of a smaller backup
filter. The classifier answers "maybe a key" for hosts that look like
phishing; the backup filter holds the keys the classifier misses, so
there are still no false negatives. If the classifier is good, the
backup is small and the whole thing beats a classic filter on memory at
the same false-positive rate.

Writes metrics.json; every number in the README comes from it.
"""

import json
import pathlib

import numpy as np
import pandas as pd

from src.bloom import BloomFilter
from src.model import HostModel

ROOT = pathlib.Path(__file__).resolve().parent
SEED = 3
TARGETS = [0.02, 0.01, 0.005, 0.001]
BUCKETS = [2**b for b in range(10, 17)]
MODEL_SHARE = [0.25, 0.5, 0.75]  # share of the FPR budget spent by the model


def normalize(url: str) -> str:
    text = url.strip().lower()
    if "://" in text:
        text = text.split("://", 1)[1]
    for stop in "/?#":
        text = text.split(stop, 1)[0]
    host = text.rsplit("@", 1)[-1].split(":", 1)[0]
    return (host[4:] if host.startswith("www.") else host).rstrip(".")


def learned(keys, model, threshold, backup_fpr, key_scores):
    misses = [k for k, s in zip(keys, key_scores) if s < threshold]
    backup = BloomFilter(len(misses), backup_fpr) if misses else None
    for k in misses:
        backup.add(k)
    return backup, len(misses)


def measured_fpr(model, threshold, backup, hosts, scores) -> float:
    hits = 0
    for h, s in zip(hosts, scores):
        if s >= threshold or (backup is not None and h in backup):
            hits += 1
    return hits / len(hosts)


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv",
                     encoding="utf-8-sig", usecols=["URL", "label"])
    df["host"] = df["URL"].map(normalize)
    df = df[df["host"] != ""]
    labels = df.groupby("host")["label"].agg(lambda s: set(s))
    keys = sorted(h for h, l in labels.items() if l == {0})  # phishing only
    others = np.array(sorted(h for h, l in labels.items() if l == {1}))
    key_set = set(keys)
    rng = np.random.default_rng(SEED)
    rng.shuffle(others)
    n = len(others)
    neg_train, neg_val, neg_test = others[: n // 2], others[n // 2: 3 * n // 4], others[3 * n // 4:]
    neg_train, neg_val, neg_test = list(neg_train), list(neg_val), list(neg_test)

    results = {"data": {"keys_phishing_hosts": len(keys), "non_keys_train": len(neg_train),
                        "non_keys_validation": len(neg_val), "non_keys_test": len(neg_test)},
               "classic": {}, "learned": {}}

    for f in TARGETS:
        bf = BloomFilter(len(keys), f)
        for k in keys:
            bf.add(k)
        shifted = [h.rsplit(".", 1)[0] + "." + ["xyz", "top", "online", "info"][i % 4]
                   for i, h in enumerate(neg_test)]
        shifted = [h for h in shifted if h not in key_set]
        results["classic"][str(f)] = {
            "shifted_query_fpr": round(sum(h in bf for h in shifted) / len(shifted), 5),
            "bytes": round(bf.size_bytes),
            "measured_fpr": round(sum(h in bf for h in neg_test) / len(neg_test), 5),
        }
        print("classic", f, results["classic"][str(f)], flush=True)

    models = {}
    for b in BUCKETS:
        m = HostModel(b, SEED).fit(keys, neg_train)
        models[b] = (m, m.scores(keys), m.scores(neg_val), m.scores(neg_test))
        print("model", b, flush=True)

    for f in TARGETS:
        best = None
        for b, (m, ks, vs, ts) in models.items():
            for share in MODEL_SHARE:
                f_model = f * share
                threshold = float(np.quantile(vs, 1 - f_model))
                f_backup = (f - f_model) / (1 - f_model)
                backup, missed = learned(keys, m, threshold, f_backup, ks)
                size = m.size_bytes + (backup.size_bytes if backup else 0)
                val_fpr = measured_fpr(m, threshold, backup, neg_val, vs)
                if val_fpr <= f * 1.1 and (best is None or size < best["bytes"]):
                    best = {
                        "bytes": round(size), "model_bytes": round(m.size_bytes),
                        "backup_bytes": round(backup.size_bytes if backup else 0),
                        "buckets": b, "model_fpr_share": share,
                        "keys_in_backup": missed, "validation_fpr": round(val_fpr, 5),
                        "_obj": (m, threshold, backup, ts),
                    }
        m, threshold, backup, ts = best.pop("_obj")
        best["measured_fpr"] = round(measured_fpr(m, threshold, backup, neg_test, ts), 5)
        best["no_false_negatives"] = all(
            s >= threshold or (backup is not None and k in backup)
            for k, s in zip(keys, models[best["buckets"]][1]))
        # Shifted queries: the same legitimate test hosts moved to cheap TLDs
        # that phishing favours. None are keys. A classic filter's FPR does
        # not depend on the query; a learned one's does.
        shifted = [h.rsplit(".", 1)[0] + "." + ["xyz", "top", "online", "info"][i % 4]
                   for i, h in enumerate(neg_test)]
        shifted = [h for h in shifted if h not in key_set]
        best["shifted_query_fpr"] = round(measured_fpr(m, threshold, backup, shifted,
                                                       m.scores(shifted)), 5)
        best["vs_classic"] = round(best["bytes"] / results["classic"][str(f)]["bytes"], 3)
        results["learned"][str(f)] = best
        print("learned", f, best, flush=True)

    (ROOT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
