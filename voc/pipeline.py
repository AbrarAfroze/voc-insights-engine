"""VoC theme discovery pipeline.

1. Clean + filter low-content responses ("n/a", "fine", "ok").
2. Vectorise: word TF-IDF (1-2 grams) + char_wb TF-IDF (3-5 grams, robust to typos).
   Optional: pass `encoder=` any callable(list[str]) -> np.ndarray, e.g. a sentence-transformers model.
3. LSA (TruncatedSVD) + L2 normalisation -> dense semantic space.
4. K-means; k chosen by silhouette over a range.
5. Label each cluster with class-based TF-IDF (c-TF-IDF) keywords.
"""
import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

GENERIC = {"doesn", "don", "isn", "ups", "actually", "likes", "super", "week", "lot", "just", "really", "overall", "honestly", "fair", "general", "team", "generally", "really", "very", "great", "good", "thanks", "thank", "love", "keep", "product"}
STOP = list(ENGLISH_STOP_WORDS | GENERIC)


def load(path):
    return pd.read_csv(path, keep_default_na=False)     # "n/a" is a real comment, not a missing value


def is_substantive(text: str, min_tokens: int = 3) -> bool:
    toks = [t for t in re.findall(r"[a-z]+", text.lower()) if t not in ENGLISH_STOP_WORDS]
    return len(toks) >= min_tokens


def embed(texts, n_components=20, seed=0, encoder=None):
    if encoder is not None:
        return normalize(np.asarray(encoder(list(texts))))
    w = TfidfVectorizer(ngram_range=(1, 2), stop_words=STOP, sublinear_tf=True, min_df=2).fit_transform(texts)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2).fit_transform(texts)
    X = hstack([w, c * 0.6]).tocsr()
    svd = TruncatedSVD(n_components=min(n_components, X.shape[1] - 1), random_state=seed)
    return normalize(svd.fit_transform(X))


def choose_k(Z, k_range=range(5, 13), seed=0):
    scores = {k: silhouette_score(Z, KMeans(k, random_state=seed, n_init=10).fit_predict(Z)) for k in k_range}
    return max(scores, key=scores.get), scores


def ctfidf_labels(texts, labels, top_n=4):
    docs = pd.Series(list(texts)).groupby(np.asarray(labels)).apply(" ".join)
    cv = CountVectorizer(ngram_range=(1, 2), stop_words=STOP, min_df=2, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b")
    tf = cv.fit_transform(docs).toarray().astype(float)
    tf = tf / tf.sum(1, keepdims=True)
    idf = np.log(1 + tf.shape[0] / (tf > 0).sum(0))         # class-level IDF
    score = tf * idf; vocab = np.array(cv.get_feature_names_out()); out = {}
    for i, cl in enumerate(docs.index):
        terms = []
        for t in vocab[score[i].argsort()[::-1]]:
            if not any(w in x.split() for x in terms for w in t.split()): terms.append(t)
            if len(terms) == top_n: break
        out[cl] = terms
    return out


def merge_similar(Z, labels, threshold=0.55):
    """Over-cluster then merge: join clusters whose centroids have cosine similarity >= threshold."""
    labels = labels.copy()
    while True:
        ids = np.unique(labels)
        C = normalize(np.vstack([Z[labels == i].mean(0) for i in ids]))
        S = C @ C.T; np.fill_diagonal(S, -1)
        i, j = np.unravel_index(S.argmax(), S.shape)
        if S[i, j] < threshold: break
        labels[labels == ids[j]] = ids[i]
    _, labels = np.unique(labels, return_inverse=True)
    return labels


def auto_merge(Z, raw, grid=(0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)):
    """Pick the merge threshold that maximises silhouette (label-free), keeping >= 4 themes."""
    best = (silhouette_score(Z, raw), None, raw)
    for th in grid:
        lab = merge_similar(Z, raw, th)
        if len(np.unique(lab)) < 4 or len(np.unique(lab)) == len(np.unique(raw)): continue
        sc = silhouette_score(Z, lab)
        if sc > best[0]: best = (sc, th, lab)
    return best[2], best[1]


def discover(df, k=None, seed=0, encoder=None, merge_threshold=None):
    d = df.copy()
    d["substantive"] = d.comment.map(is_substantive)
    s = d[d.substantive]
    Z = embed(s.comment, seed=seed, encoder=encoder)
    if k is None: k, _ = choose_k(Z, seed=seed)
    raw = KMeans(k, random_state=seed, n_init=20).fit_predict(Z)
    if merge_threshold == "auto": lab, _ = auto_merge(Z, raw)
    elif merge_threshold: lab = merge_similar(Z, raw, merge_threshold)
    else: lab = raw
    k = len(np.unique(lab))
    d.loc[s.index, "cluster"] = lab
    d["cluster"] = d.cluster.fillna(-1).astype(int)
    labels = ctfidf_labels(s.comment, lab)
    d["theme_keywords"] = d.cluster.map(lambda c: ", ".join(labels.get(c, ["(low-content / no comment)"])))
    return d, k
