"""Read Zen CSVs, keeping the original test dictionaries opaque until evaluation."""
import csv
import gzip
from collections import Counter
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
from scipy.sparse import csr_matrix

csv.field_size_limit(16_000_000)


def ratings(field):
    # The archive uses single-quoted numeric keys.
    return orjson.loads(field.replace("'", '"'))


def sample(directory, seed, modulus=6):
    directory = Path(directory)
    cache = directory / f"sample-{seed}-{modulus}.csv"
    stats = cache.with_suffix(".json")
    if not (cache.exists() and stats.exists()):
        users, items, counts = set(), set(), Counter()
        with gzip.open(directory / "user_ratings.gz", "rt", encoding="utf8") as src, \
                cache.with_suffix(".tmp").open("w", newline="") as out:
            writer = csv.writer(out)
            for row in csv.DictReader(src):
                uid = int(row["userId"])
                train = ratings(row["trainRatings"])
                assert uid not in users
                users.add(uid)
                items.update(train)
                counts.update(train.values())
                if (uid + seed) % modulus == 0:
                    writer.writerow([uid, row["trainRatings"], row["testRatings"]])
        cache.with_suffix(".tmp").replace(cache)
        stats.write_bytes(orjson.dumps([len(users), len(items), counts[0], counts[1]]))
        assert set(counts) == {0, 1}
    return cache, orjson.loads(stats.read_bytes())


def split(cache, seed):
    """Shuffle within user. Encode observed ratings as 1 (negative) / 2 (positive)."""
    rng = np.random.default_rng(seed)
    ids, users, pointers = {}, [], [0]
    indices, values, parts = [], [], []
    with cache.open(newline="") as src:
        for uid, train, _ in csv.reader(src):
            users.append(uid)
            row = ratings(train)
            n = len(row)
            indices.extend(ids.setdefault(i, len(ids)) for i in row)
            values.extend(row.values())
            part = np.zeros(n, dtype=np.int8)
            perm = rng.permutation(n)
            part[perm[:n // 5]] = 1
            part[perm[n // 5:3 * n // 10]] = 2
            parts.append(part)
            pointers.append(len(indices))
    part = np.concatenate(parts)
    indices = np.asarray(indices, dtype=np.int32)
    values = np.asarray(values, dtype=np.int8) + 1
    shape = len(users), len(ids)
    matrices = []
    for k in range(3):
        v = np.where(part == k, values, 0).astype(np.int8)
        m = csr_matrix((v, indices.copy(), pointers), shape=shape)
        m.eliminate_zeros()
        m.sort_indices()
        matrices.append(m)
    return np.array(list(ids)), matrices


def metadata(directory, ids):
    wanted = set(ids)
    records = {}
    with gzip.open(Path(directory) / "item_meta.gz", "rt", encoding="utf8") as src:
        for row in csv.DictReader(src):
            if row["itemId"] in wanted:
                records[row["itemId"]] = (row["title"], row["content"][:2500])
    return pd.DataFrame([records.get(i, ("", "")) for i in ids], columns=["title", "body"])
