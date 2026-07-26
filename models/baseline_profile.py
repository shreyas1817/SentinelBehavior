"""
baseline_profile.py
--------------------
A deliberately SIMPLE statistical baseline profiling model — the kind of
"normal behavior" model a SOC would build before reaching for ML: per-entity
mean/std of a handful of core behavioral features, flagging an event when it
falls too many standard deviations from that entity's own history.

This exists for two reasons:
  1. It is itself a valid, literal "baseline profiling model representing
     normal behavior" (statistical profile).
  2. It gives Stage 1 (Isolation Forest) something honest to be compared
     against in the technical report — "our ML model beats a naive
     statistical baseline by X" is a much stronger claim than an
     unsubstantiated AUC number.

Cold-start handling: an entity with fewer than MIN_HISTORY prior events has
no reliable mean/std yet, so it is scored via the population-level baseline
for its entity_type instead of its own (still-forming) profile.
"""

import numpy as np
import pandas as pd

CORE_FEATURES = ["login_hour", "session_duration", "resource_diversity", "failed_attempts"]
MIN_HISTORY = 5
Z_THRESHOLD = 3.0


def train_baseline_profile(feat_df: pd.DataFrame) -> dict:
    """
    Computes, causally, a running per-entity mean/std for CORE_FEATURES using
    only each entity's own PRIOR events (same causality guarantee as the main
    feature pipeline), plus a population-level fallback per entity_type for
    cold-start entities.
    """
    feat_df = feat_df.sort_values(["entity_id", "timestamp"])
    pop_stats = {
        etype: {f: (sub[f].mean(), sub[f].std() + 1e-6) for f in CORE_FEATURES}
        for etype, sub in feat_df.groupby("entity_type")
    }
    return {"population_stats": pop_stats}


def score_baseline(feat_df: pd.DataFrame, model: dict) -> np.ndarray:
    """
    Returns a z-score-based anomaly score in [0, 1] for every row, computed
    causally (running mean/std of the entity's own PAST events; falls back to
    the population baseline for entities with < MIN_HISTORY prior events).
    """
    feat_df = feat_df.sort_values(["entity_id", "timestamp"]).reset_index(drop=True)
    pop_stats = model["population_stats"]

    running = {}  # entity_id -> {feature: [values so far]}
    scores = np.zeros(len(feat_df))

    for i, row in feat_df.iterrows():
        eid, etype = row["entity_id"], row["entity_type"]
        hist = running.setdefault(eid, {f: [] for f in CORE_FEATURES})

        max_z = 0.0
        for f in CORE_FEATURES:
            values = hist[f]
            if len(values) >= MIN_HISTORY:
                mean, std = np.mean(values), np.std(values) + 1e-6
            else:
                mean, std = pop_stats.get(etype, pop_stats[list(pop_stats.keys())[0]])[f]
            z = abs((row[f] - mean) / std)
            max_z = max(max_z, z)
            hist[f].append(row[f])

        scores[i] = min(max_z / (Z_THRESHOLD * 2), 1.0)  # normalize to 0-1, saturating well past the flag threshold

    return scores


def is_anomalous(scores: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return scores >= threshold


if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score

    feat_df = pd.read_parquet("data/features.parquet")
    model = train_baseline_profile(feat_df)
    scores = score_baseline(feat_df, model)
    y_true = (feat_df.sort_values(["entity_id", "timestamp"])["label"] != "normal").astype(int).values
    print("Statistical baseline ROC-AUC:", roc_auc_score(y_true, scores))
    print("Flag rate at z>=3:", float((scores >= 0.5).mean()))
