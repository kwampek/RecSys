"""Common eligibility, fixed denominators, and held-out comparisons."""
import csv

import numpy as np
import pandas as pd

from .data import ratings


def test_targets(cache, item_ids, known):
    mapping = {item: j for j, item in enumerate(item_ids)}
    total, rows = [], []
    with cache.open(newline="") as src:
        for _, _, test in csv.reader(src):
            positive = [i for i, rating in ratings(test).items() if rating == 1]
            total.append(len(positive))
            rows.append([mapping[i] for i in positive if i in mapping])
    return eligible(total, rows, known, known)


def validation_targets(valid, V, H, A):
    targets = (V == 2).tocsr()
    rows = [targets.indices[start:end] for start, end in zip(targets.indptr, targets.indptr[1:])]
    return eligible((valid == 2).getnnz(axis=1), rows, H + A, H)


def eligible(total, rows, seen, anchors):
    eligible_users = (anchors == 2).getnnz(axis=1) > 0
    assert len(rows) == len(eligible_users)
    counts = [np.asarray(total), np.array([len(row) for row in rows])]
    targets = []
    for u, row in enumerate(rows):
        start, end = seen.indptr[u:u+2]
        targets.append(set(row).difference(seen.indices[start:end]))
    counts.append(np.array(list(map(len, targets))))
    counts.append(counts[-1] * eligible_users)
    for u in np.flatnonzero(~eligible_users):
        targets[u].clear()
    report = pd.DataFrame([[len(rows), sum(total)]] +
                          [[(v > 0).sum(), v.sum()] for v in counts],
                          index=["Подвыборка", "Есть единица", "В каталоге",
                                 "Не встречалась", "Есть опора"],
                          columns=["Пользователи", "Цели"])
    report[["Убрано пользователей", "Убрано целей"]] = -report.diff().fillna(0).astype(int)
    return targets, report


def measure(recs, targets, k):
    """Negative padding never scores. IDCG counts even unretrieved positives."""
    users = np.array([i for i, t in enumerate(targets) if t])
    truth = np.array([len(targets[u]) for u in users])
    hits = np.array([[j in targets[u] for j in recs[u, :k]] for u in users])
    weights = 1 / np.log2(np.arange(k) + 2)
    ideal = weights.cumsum()[np.minimum(k, truth) - 1]
    return pd.DataFrame({f"NDCG@{k}": hits @ weights / ideal,
                         f"Recall@{k}": hits.sum(axis=1) / truth}, index=users)


def group_scores(pairs, H, V, targets, k):
    """Evaluate the same observed candidates for both orderings per (user, anchor)."""
    groups, examples = [], []
    n_items = H.shape[1]
    edges = pairs.groupby("source").indices
    dst = pairs.item.to_numpy()
    scores = pairs[["rel", "attr"]].to_numpy()
    observed = np.zeros(n_items, dtype=np.int8)
    for u, truth in enumerate(targets):
        if not truth:
            continue
        v = slice(*V.indptr[u:u+2])
        observed[V.indices[v]] = V.data[v]
        h = slice(*H.indptr[u:u+2])
        for a in H.indices[h][H.data[h] == 2]:
            if a not in edges:
                continue
            ix = edges[a]
            y = observed[dst[ix]]
            if y.max(initial=0) < 2:
                continue
            rated = ix[y > 0]
            grades = y[y > 0] - 1
            discounts = 1 / np.log2(np.arange(min(k, len(grades))) + 2)
            ideal = discounts[:grades.sum()].sum()
            order = np.argsort(-scores[rated], axis=0, kind="stable")[:k]
            ndcg = discounts @ grades[order] / ideal
            groups.append((u, a, len(rated), grades.min() == 0, *ndcg))
            if len(rated) >= 4 and ndcg[1] > ndcg[0] and len(examples) < 25:
                examples.append((a, rated, grades))
        observed[V.indices[v]] = 0
    return pd.DataFrame(groups, columns=["user", "anchor", "size", "mixed", "rel", "attr"]), examples
