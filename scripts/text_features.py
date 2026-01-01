from __future__ import annotations

import string

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin


class TextStatsTransformer(BaseEstimator, TransformerMixin):
    """
    Hand-crafted text features that help catch anomalies TF-IDF may miss
    (e.g., emoji bursts, very long runs, non-ascii spikes, odd punctuation).
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = list(X)
        feats = np.zeros((len(X), 9), dtype=np.float32)
        for i, s in enumerate(X):
            s = "" if s is None else str(s)
            n = len(s)
            if n == 0:
                continue

            num_digits = sum(ch.isdigit() for ch in s)
            num_upper = sum(ch.isupper() for ch in s)
            num_space = sum(ch.isspace() for ch in s)
            num_ascii = sum(ord(ch) < 128 for ch in s)
            num_punct = sum(ch in string.punctuation for ch in s)
            uniq_ratio = len(set(s)) / n
            non_ascii_ratio = (n - num_ascii) / n

            # Longest run of the same character (e.g., "AAAAAA" / "!!!!!!")
            max_run = 1
            run = 1
            for a, b in zip(s, s[1:]):
                if a == b:
                    run += 1
                    if run > max_run:
                        max_run = run
                else:
                    run = 1

            feats[i] = np.array(
                [
                    n,
                    num_digits / n,
                    num_upper / n,
                    num_space / n,
                    num_punct / n,
                    uniq_ratio,
                    non_ascii_ratio,
                    max_run,
                    (num_digits > 0 and any(ch in "$€£%" for ch in s)),  # small "money-like" signal
                ],
                dtype=np.float32,
            )
        return sp.csr_matrix(feats)

