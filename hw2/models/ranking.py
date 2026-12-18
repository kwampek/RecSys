"""Fit pair and user gradient boosters on disjoint subsets of users in A."""
import numpy as np
import pandas as pd

from .candidates import ATTR, adjacency, booster, top_indices


def train_pairs(pairs, H, A, users, seed):
    pos = (H[users] == 2).astype(np.float32)
    a, b = pairs.source.to_numpy(), pairs.item.to_numpy()
    X, weights, y = [], [], []
    for label in [0, 1]:
        feedback = (A[users] == label + 1).astype(np.float32)
        counts = np.asarray((pos.T @ feedback).tocsr()[a, b]).ravel()
        mask = (counts > 0) & pairs.keep.to_numpy()
        weights.append(counts[mask])
        y.append(np.full(mask.sum(), label))
        X.append(pairs.loc[mask, ATTR])
    model = booster(seed).fit(pd.concat(X), np.concatenate(y),
                              sample_weight=np.concatenate(weights))
    # Also score rejected neighbors for the ablation with the same frozen model.
    pairs["attr"] = model.predict_proba(pairs[ATTR])[:, 1]
    return [int(w.sum()) for w in weights]


def shortlist(anchors, seen, pairs, m):
    """Reciprocal square-root ranks within retrieval channel, before filtering."""
    n = anchors.shape[1]
    graph = adjacency(pairs, pairs.weight, n)
    likes = (anchors == 2).astype(np.float32)
    blocks = []
    for start in range(0, anchors.shape[0], 256):
        sl = slice(start, start + 256)
        x = (likes[sl] @ graph).toarray()
        x[seen[sl].nonzero()] = 0
        best = top_indices(x, m)
        best[np.take_along_axis(x, best, axis=1) == 0] = -1
        blocks.append(best)
    return np.vstack(blocks)


def aggregate(anchors, pairs, candidates):
    """One feature row per (user, candidate), preserving shortlist order."""
    n = anchors.shape[1]
    likes = (anchors == 2).astype(np.float32)
    neg = (anchors == 1).astype(np.float32)
    row, col = np.where(candidates >= 0)
    item = candidates[row, col]
    result = {}
    for key in ["weight", "rel", "attr", "rp3", "lsa", "conditional"]:
        graph = adjacency(pairs, pairs[key], n)
        vals = []
        for start in range(0, likes.shape[0], 256):
            sl = slice(start, start + 256)
            mat = (likes[sl] @ graph).toarray()
            vals.append(np.take_along_axis(mat, candidates[sl], axis=1))
        result[key] = np.vstack(vals)[row, col]
    counts = adjacency(pairs, np.ones(len(pairs)), n)
    result["support"] = np.asarray((likes @ counts).tocsr()[row, item]).ravel()
    result["negative"] = np.asarray((neg @ counts).tocsr()[row, item]).ravel()
    for key in ["rel", "attr", "lsa", "conditional"]:
        result[key + "_mean"] = result[key] / result["support"]
    result["history"] = likes.getnnz(axis=1)[row]
    result["position"] = col
    info = pairs.drop_duplicates("item").set_index("item")
    for key in ["likes", "rate"]:
        result[key] = info[key].reindex(range(n)).to_numpy()[item]
    return pd.DataFrame(result, dtype=np.float32)


def train_users(H, A, filtered, users, m, seed):
    features, labels = [], []
    for start in range(0, len(users), 512):
        sl = users[start:start+512]
        top = shortlist(H[sl], H[sl], filtered, m)
        row, col = np.where(top >= 0)
        obs = np.asarray(A[sl].tocsr()[row, top[row, col]]).ravel()
        # Aggregate only for observed items, preserving the original positions.
        top[row[obs == 0], col[obs == 0]] = -1
        features.append(aggregate(H[sl], filtered, top))
        labels.append(obs[obs > 0] - 1)
    y = np.concatenate(labels)
    ranker = booster(seed).fit(pd.concat(features), y)
    return ranker, np.bincount(y)


def popularity(known, H, k):
    order = np.argsort(-(H == 2).getnnz(axis=0), kind="stable")
    out = []
    for lo, hi in zip(known.indptr, known.indptr[1:]):
        prefix = order[:k + hi - lo]
        out.append(prefix[~np.isin(prefix, known.indices[lo:hi])][:k])
    return np.array(out)


def recommend(known, pairs, model, fallback, m, k):
    """Rank the same M candidates three ways, without accessing test labels."""
    result = {key: [] for key in ["rel", "attr", "personal"]}
    for start in range(0, known.shape[0], 512):
        sl = slice(start, start + 512)
        top = shortlist(known[sl], known[sl], pairs, m)
        features = aggregate(known[sl], pairs, top)
        personal = model.predict_proba(features)[:, 1]
        for key in result:
            scores = np.full(top.shape, -np.inf)
            if key == "personal":
                scores[top >= 0] = personal
            else:
                scores[top >= 0] = features[key] / np.sqrt(features.support)
            order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
            recs = np.take_along_axis(top, order, axis=1)
            for u in np.flatnonzero(recs[:, -1] < 0):
                fill = fallback[start + u]
                missing = recs[u] < 0
                recs[u, missing] = fill[~np.isin(fill, recs[u])][:missing.sum()]
            result[key].append(recs)
    return {key: np.vstack(blocks) for key, blocks in result.items()}
