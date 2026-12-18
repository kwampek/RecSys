"""Hybrid i2i retrieval and weak supervision."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import normalize
from sklearn.ensemble import HistGradientBoostingClassifier


def booster(seed, iterations=70):
    return HistGradientBoostingClassifier(
        max_iter=iterations, learning_rate=0.09, max_leaf_nodes=15,
        min_samples_leaf=60, l2_regularization=2, early_stopping=False, random_state=seed
    )


def top_indices(scores, k):
    selected = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    values = np.take_along_axis(scores, selected, axis=1)
    return np.take_along_axis(selected, np.argsort(-values, axis=1), axis=1)


def sparse_cosines(matrix, a, b):
    chunks = []
    for sl in range(0, len(a), 4096):
        batch = slice(sl, sl + 4096)
        cos = matrix[a[batch]].multiply(matrix[b[batch]]).sum(axis=1)
        chunks.append(np.asarray(cos).ravel())
    return np.concatenate(chunks)


def retrieve(history, meta, seed, graph_k=80, text_k=20, beta=0.5, dim=64):
    # RP3beta with alpha=1 on the positive bipartite graph.
    pos = (history == 2).astype(np.float32)
    count = pos.getnnz(axis=0).astype(np.float32)
    views = history.getnnz(axis=0).astype(np.float32)
    degree = pos.getnnz(axis=1).astype(np.float32)
    walk = pos.multiply((1 / degree.clip(1))[:, None]).tocsr()
    body = TfidfVectorizer(sublinear_tf=True, min_df=3, max_df=0.2,
                          max_features=60000, dtype=np.float32).fit_transform(meta.body)
    latent = normalize(TruncatedSVD(dim, n_iter=5, random_state=seed).fit_transform(body))
    title = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2,
                            dtype=np.float32).fit_transform(meta.title)
    exposed_all = history.astype(bool).astype(np.float32)
    blocks = []
    for start in range(0, len(count), 256):
        a = np.arange(start, min(start + 256, len(count)))
        row = np.arange(len(a))[:, None]
        left = pos[:, a].T.tocsr()
        graph = (left @ walk).toarray() / count[a, None] / (count ** beta)
        sem = latent[a] @ latent.T
        graph[row[:, 0], a] = -np.inf
        sem[row[:, 0], a] = -np.inf
        g = top_indices(graph, graph_k)
        # Fill the text quota with previously unseen neighbors.
        saved = sem[row, g]
        sem[row, g] = -np.inf
        t = top_indices(sem, text_k)
        sem[row, g] = saved
        b = np.hstack((g, t))
        co = (left @ pos).toarray()[row, b]
        exposed = (left @ exposed_all).toarray()[row, b]
        blocks.append(pd.DataFrame({
            "source": np.repeat(a, b.shape[1]), "item": b.ravel(),
            "rp3": graph[row, b].ravel(), "lsa": sem[row, b].ravel(),
            "common": co.ravel(), "exposed": exposed.ravel(),
            "from_graph": np.tile(np.arange(b.shape[1]) < graph_k, len(a)).astype(int)
        }))
    pairs = pd.concat(blocks, ignore_index=True)
    a, b = pairs.source.to_numpy(), pairs.item.to_numpy()
    pairs["title_cos"] = sparse_cosines(title, a, b)
    pairs["cos"] = pairs.common / np.sqrt(count[a] * count[b])
    pairs["likes"] = count[b]
    pairs["views"] = views[b]
    pairs["rate"] = (count[b] + 30 * count.sum() / views.sum()) / (views[b] + 30)
    pairs["conditional"] = (pairs.common + 15 * pairs.rate) / (pairs.exposed + 15)
    pairs["lift"] = pairs.conditional / pairs.rate
    pairs["source_likes"] = count[a]
    return pairs, sparse_cosines(body, a, b)


REL = ["rp3", "cos", "lsa", "title_cos", "from_graph", "lift"]
ATTR = REL + ["rel", "common", "exposed", "likes", "views", "rate",
              "conditional", "source_likes"]


def relevance(pairs, lexical, seed, cutoff=0.08, keep=0.6):
    # Hold out entire anchor IDs. Remove mirror copies of evaluation pairs.
    src, dst = pairs.source.to_numpy(), pairs.item.to_numpy()
    held = np.random.default_rng(seed).random(src.max() + 1) < 0.2
    train, check = ~held[src] & ~held[dst], held[src]
    labels = lexical >= cutoff
    model = booster(seed).fit(pairs.loc[train, REL], labels[train])
    pairs["rel"] = model.predict_proba(pairs[REL])[:, 1]
    threshold = np.quantile(pairs.rel[train], 1 - keep)
    pairs["keep"] = pairs.rel >= threshold
    results = []
    for name, mask in [("До", check), ("После", check & pairs.keep.to_numpy())]:
        results.append([name, mask.sum(), mask.sum() / held.sum(), labels[mask].mean()])
    metrics = pd.DataFrame(results, columns=["Списки", "Пар", "Средняя длина", "Доля связанных"])
    return metrics, dict(train=int(train.sum()), check=int(check.sum()),
                         threshold=threshold, auc=roc_auc_score(labels[check], pairs.rel[check]),
                         ap=average_precision_score(labels[check], pairs.rel[check])), check


def adjacency(pairs, values, n):
    return csr_matrix((np.asarray(values, dtype=np.float32), (pairs.source, pairs.item)),
                      shape=(n, n))
