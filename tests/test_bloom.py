from src.bloom import BloomFilter


def test_no_false_negatives_and_fpr_near_target():
    keys = [f"key-{i}.example" for i in range(20_000)]
    bf = BloomFilter(len(keys), 0.01)
    for k in keys:
        bf.add(k)
    assert all(k in bf for k in keys)
    others = [f"other-{i}.example" for i in range(50_000)]
    fpr = sum(o in bf for o in others) / len(others)
    assert 0.006 < fpr < 0.014, fpr
