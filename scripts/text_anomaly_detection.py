#!/usr/bin/env python3
"""
Unsupervised anomaly detection for text data.

Approach:
  1) Vectorize text with TF-IDF over character n-grams (robust for noisy text).
  2) Fit Isolation Forest on "normal" / baseline text.
  3) Score new texts; higher anomaly_score => more anomalous.

Typical use:
  - Train on historical normal messages/log lines/emails, one per line.
  - Score new incoming lines and flag the outliers.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

if __name__ == "__main__" and __package__ is None:
    # Allow running as: python3 scripts/text_anomaly_detection.py
    # while still importing from the repository root as a package (scripts.*).
    import sys

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

from scripts.text_features import TextStatsTransformer


@dataclass(frozen=True)
class ModelBundle:
    featurizer: FeatureUnion
    model: IsolationForest
    threshold: float
    config: dict


def _read_lines(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    lines: List[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s:
                lines.append(s)
    return lines


def _anomaly_scores(model: IsolationForest, X) -> np.ndarray:
    # score_samples: higher => more normal, lower => more anomalous
    # We flip the sign so "higher => more anomalous" for easier thresholding/sorting.
    return (-model.score_samples(X)).astype(float)


def train(
    train_texts: Iterable[str],
    *,
    contamination: float,
    ngram_min: int,
    ngram_max: int,
    max_features: int,
    min_df: int,
    random_state: int,
) -> ModelBundle:
    train_texts = list(train_texts)
    if len(train_texts) < 10:
        raise ValueError("Need at least 10 training lines of 'normal' text.")

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(ngram_min, ngram_max),
        max_features=max_features,
        min_df=min_df,
        lowercase=True,
        strip_accents="unicode",
    )
    stats = Pipeline(
        [
            ("stats", TextStatsTransformer()),
            ("scale", StandardScaler(with_mean=False)),
        ]
    )
    featurizer = FeatureUnion(
        [
            ("tfidf", vectorizer),
            ("stats", stats),
        ]
    )
    X = featurizer.fit_transform(train_texts)

    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X)

    scores = _anomaly_scores(model, X)
    # Threshold at the (1 - contamination) quantile of training scores.
    # Example: contamination=0.02 => top 2% most anomalous training points are above threshold.
    threshold = float(np.quantile(scores, 1.0 - contamination))

    config = {
        "contamination": contamination,
        "ngram_min": ngram_min,
        "ngram_max": ngram_max,
        "max_features": max_features,
        "min_df": min_df,
        "random_state": random_state,
    }
    return ModelBundle(featurizer=featurizer, model=model, threshold=threshold, config=config)


def save(bundle: ModelBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "featurizer": bundle.featurizer,
            "model": bundle.model,
            "threshold": bundle.threshold,
            "config": bundle.config,
        },
        path,
    )


def load(path: Path) -> ModelBundle:
    obj = joblib.load(path)
    return ModelBundle(
        featurizer=obj["featurizer"],
        model=obj["model"],
        threshold=float(obj["threshold"]),
        config=dict(obj.get("config", {})),
    )


def score_texts(bundle: ModelBundle, texts: Iterable[str]) -> List[dict]:
    texts = list(texts)
    X = bundle.featurizer.transform(texts)
    scores = _anomaly_scores(bundle.model, X)
    results: List[dict] = []
    for text, score in zip(texts, scores):
        results.append(
            {
                "text": text,
                "anomaly_score": float(score),
                "is_anomaly": bool(score >= bundle.threshold),
                "threshold": float(bundle.threshold),
            }
        )
    return results


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anomaly detection for text data (TF-IDF + IsolationForest).")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train a model from normal text lines.")
    p_train.add_argument("--train-file", required=True, help="Path to training text file (one line per example).")
    p_train.add_argument("--model-out", default="scripts/text_anomaly_model.joblib", help="Output model path.")
    p_train.add_argument("--contamination", type=float, default=0.02, help="Expected anomaly rate (0..0.5).")
    p_train.add_argument("--ngram-min", type=int, default=3, help="Min character n-gram length.")
    p_train.add_argument("--ngram-max", type=int, default=5, help="Max character n-gram length.")
    p_train.add_argument("--max-features", type=int, default=50000, help="Max TF-IDF features.")
    p_train.add_argument("--min-df", type=int, default=1, help="Min document frequency for features.")
    p_train.add_argument("--random-state", type=int, default=42, help="Random seed.")

    p_score = sub.add_parser("score", help="Score texts using a trained model.")
    p_score.add_argument("--model", required=True, help="Path to a trained model .joblib.")
    p_score.add_argument("--input-file", help="Texts to score (one line per example).")
    p_score.add_argument("--text", action="append", help="A text to score (can be provided multiple times).")
    p_score.add_argument("--only-anomalies", action="store_true", help="Only output anomalous lines.")

    return p.parse_args()


def main() -> int:
    args = _parse_args()

    if args.cmd == "train":
        train_file = Path(args.train_file)
        model_out = Path(args.model_out)
        train_lines = _read_lines(train_file)

        if not (0.0 < args.contamination <= 0.5):
            raise ValueError("--contamination must be in (0, 0.5].")
        if args.ngram_min < 1 or args.ngram_max < args.ngram_min:
            raise ValueError("Invalid --ngram-min/--ngram-max.")
        if args.max_features < 1000:
            raise ValueError("--max-features should be at least 1000.")
        if args.min_df < 1:
            raise ValueError("--min-df must be >= 1.")

        bundle = train(
            train_lines,
            contamination=float(args.contamination),
            ngram_min=int(args.ngram_min),
            ngram_max=int(args.ngram_max),
            max_features=int(args.max_features),
            min_df=int(args.min_df),
            random_state=int(args.random_state),
        )
        save(bundle, model_out)

        summary = {
            "model_out": str(model_out),
            "train_examples": len(train_lines),
            "threshold": bundle.threshold,
            "config": bundle.config,
        }
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    if args.cmd == "score":
        model_path = Path(args.model)
        bundle = load(model_path)

        texts: List[str] = []
        if args.input_file:
            texts.extend(_read_lines(Path(args.input_file)))
        if args.text:
            texts.extend([t.strip() for t in args.text if t and t.strip()])

        if not texts:
            raise ValueError("Provide --input-file and/or --text.")

        results = score_texts(bundle, texts)
        for r in results:
            if args.only_anomalies and not r["is_anomaly"]:
                continue
            print(json.dumps(r, ensure_ascii=False))
        return 0

    raise RuntimeError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())

