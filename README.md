# learned-bloom-filter

[![tests](https://github.com/solomonriaz/learned-bloom-filter/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/learned-bloom-filter/actions/workflows/tests.yml)

A classic Bloom filter against a learned one (Kraska et al., 2018, "The
Case for Learned Index Structures"), both storing a blocklist of 84,244
known phishing hostnames. The learned filter uses half the memory at the
same false-positive rate. Then the queries change slightly, and its
false-positive rate goes from 1% to 38%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="The learned filter breaks when the queries change. classic, 101 KB 0.9% queries like the training data, 1.0% shifted queries; learned, 51 KB 0.9% queries like the training data, 38.1% shifted queries">
</picture>

## The two filters

- **Classic** (`src/bloom.py`): a bit array with k hash positions per key,
  sized for the target false-positive rate (FPR).
- **Learned**: a small classifier on hostname character n-grams
  (`src/model.py`, int8 weights) flags names that look like phishing. Keys
  the classifier misses go into a smaller backup Bloom filter, so there are
  still **no false negatives**. Memory counted = model weights + backup
  filter. The model size (1K–64K weights), its share of the FPR budget and
  its threshold are chosen on a validation set of non-keys, then measured
  once on a separate test set.

## Results

From `metrics.json`, written by `python experiment.py`. Non-keys are
legitimate hostnames from the same dataset (33,698 for validation, 33,698
for test).

| Target FPR | Classic | Learned | Learned / classic | Classic FPR (test) | Learned FPR (test) |
|---:|---:|---:|---:|---:|---:|
| 2% | 85.7 KB | 41.7 KB | **0.49** | 1.97% | 1.97% |
| 1% | 100.9 KB | 51.5 KB | **0.51** | 0.92% | 0.90% |
| 0.5% | 116.1 KB | 62.1 KB | **0.54** | 0.45% | 0.52% |
| 0.1% | 151.4 KB | 91.0 KB | **0.60** | 0.13% | 0.11% |

The best model was always the 4,096-weight one (4.1 KB). Every one of the
84,244 keys is found by both filters.

## The catch: the guarantee depends on the queries

A classic filter's FPR holds for **any** query, because hashing does not
care what a name looks like. A learned filter's FPR only holds for
queries that look like its validation set.

To test this, the same legitimate test hostnames are moved to cheap
top-level domains that phishing favours (`.xyz`, `.top`, `.online`,
`.info`). None of them are keys:

| Target FPR | Classic, shifted queries | Learned, shifted queries |
|---:|---:|---:|
| 2% | 2.0% | **48.6%** |
| 1% | 1.0% | **38.1%** |
| 0.5% | 0.5% | **37.8%** |
| 0.1% | 0.08% | **16.1%** |

The model has learned that cheap TLDs mean phishing, which is true on
average but makes it answer "maybe in the blocklist" for a large share of
harmless names. For a blocklist that would mean many extra slow-path
lookups or wrongly blocked sites. Mitzenmacher (2018, "A Model for
Learned Bloom Filters") makes this point in theory; this is a measured
case.

**Takeaway:** use a learned filter only when the queries you serve look
like the ones you tuned it on, and keep checking its live FPR.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download.py   # PhiUSIIL dataset into data/
python experiment.py         # writes metrics.json, a few minutes
pytest -q
```

## Limitations

- Memory counts the bit array and int8 weights only, not code or Python
  object overhead, the same for both filters.
- Speed is not compared. A query to the learned filter runs a model, which
  is far slower than k hash lookups.
- One dataset (PhiUSIIL) and one shift. Other shifts would give other numbers.

## Data

PhiUSIIL Phishing URL Dataset (Prasad & Chandra, 2024), UCI Machine
Learning Repository, id 967, CC BY 4.0. Downloaded by the script, not
included here.

## License

MIT, for the code in this repository.
