"""Mode and categorical KNN imputation; preserve both original KNN variants."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from .config import K

def fit_mode(train):
    return SimpleImputer(strategy='most_frequent').fit(train)

def apply_mode(model, frame):
    return pd.DataFrame(model.transform(frame), index=frame.index, columns=frame.columns)

def apply_knn(reference, query, k=K):
    # Same distance and per-column vote as notebook, with integer category codes for faster comparisons. Sorted levels reproduce pandas mode tie-breaking.
    cats = [sorted(reference[c].dropna().unique()) for c in reference]
    if any(not x for x in cats):
        raise ValueError('A training feature is entirely missing.')
    # Include query-only categories in encoding so an observed novel value is counted as a mismatch, not as a missing value. No query-based fitting.
    levels = [sorted(set(x) | set(query[c].dropna().unique())) for x,c in zip(cats,reference)]
    def encode(frame):
        return np.column_stack([pd.Categorical(frame[c], categories=lev).codes for c,lev in zip(frame,levels)]).astype(np.int16)
    ref, q = encode(reference), encode(query)
    known = ref >= 0
    result = q.copy()
    fallback = [np.bincount(ref[known[:,j],j], minlength=len(lev)).argmax() for j,lev in enumerate(levels)]
    # Compute distances only once per incomplete row, using original observed values.
    for i,row in enumerate(q):
        missing = np.flatnonzero(row < 0)
        if not len(missing): continue
        valid = known & (row >= 0)
        overlap = valid.sum(axis=1)
        mismatch = ((ref != row) & valid).sum(axis=1)
        dist = np.divide(mismatch, overlap, out=np.full(len(ref), np.inf), where=overlap > 0)
        for j in missing:
            cand = np.flatnonzero(known[:,j] & np.isfinite(dist))
            if len(cand):
                nearest = cand[np.argsort(dist[cand])[:k]]
                result[i,j] = np.bincount(ref[nearest,j], minlength=len(levels[j])).argmax()
            else:
                # Defined fallback for a query with no usable neighbors.
                result[i,j] = fallback[j]
    return pd.DataFrame({c: np.asarray(lev,dtype=object)[result[:,j]] for j,(c,lev) in enumerate(zip(query,levels))},index=query.index)


def baseline_categorical_knn(query, reference, k=K):
    result = query.copy()
    known = pd.notna(reference)

    for i, row in enumerate(query):
        missing = np.where(pd.isna(row))[0]
        if len(missing) == 0:
            continue

        # distance = share of mismatches over columns both rows have observed
        valid = known & pd.notna(row)
        overlap = valid.sum(axis=1)
        mismatches = ((reference != row) & valid).sum(axis=1)
        distances = np.divide(mismatches, overlap,
                              out=np.full(len(reference), np.inf), where=overlap > 0)

        # fill each gap with the most common value among the k closest rows
        for col in missing:
            candidates = np.where(known[:, col] & np.isfinite(distances))[0]
            nearest = candidates[np.argsort(distances[candidates])[:k]]
            result[i, col] = pd.Series(reference[nearest, col]).mode().iloc[0]

    return result

def baseline_apply_knn(reference, frame, k=K):
    values = baseline_categorical_knn(frame.to_numpy(dtype=object), reference.to_numpy(dtype=object), k=k)
    return pd.DataFrame(values, index=frame.index, columns=frame.columns)
