"""
sequence_model.py
------------------
Adds an explicit SEQUENCE-AWARE detection signal on top of the per-event
feature matrix, directly targeting the "sequential behavioral data" and
"behavioral approach" requirements — this is what distinguishes
SentinelBehavior from a model that only ever looks at isolated rows.

Approach: a first-order Markov transition model over each entity_type's
resource-access sequences. During training (on the causal, per-entity-past
data — normal traffic dominates by construction since attacks are <1% of
events) we learn P(resource_t | resource_{t-1}) per entity type. At scoring
time, every event gets a `sequence_anomaly_score` = 1 - P(observed
transition), so a resource jump the entity-type population has rarely or
never made in that order scores close to 1.0.

This directly catches lateral movement (an abrupt jump into resources that
are almost never accessed right after the entity's previous resource) and
complements the point-in-time Isolation Forest score, which sees each event
independently.

Cold start: an entity's very first event has no previous resource, so it is
scored using the population's prior P(resource) instead of a transition
probability (see `_PRIOR_SMOOTHING`) — meaningful but appropriately
uncertain, rather than an artificial default.
"""

import numpy as np
import pandas as pd

_PRIOR_SMOOTHING = 1.0  # Laplace smoothing so unseen transitions aren't zero-probability


def train_sequence_model(df: pd.DataFrame) -> dict:
    """
    df must contain: entity_type, resource_accessed, and (for causality) be
    the same causal ordering used by feature_engineering — we only use
    NORMAL-labeled rows if a label column is present, so the model learns
    what legitimate sequences look like, not attack sequences.
    """
    train_df = df[df["label"] == "normal"] if "label" in df.columns else df

    all_resources = sorted(df["resource_accessed"].unique())
    transition_counts = {}   # entity_type -> {prev_resource: {resource: count}}
    resource_prior = {}      # entity_type -> {resource: count}   (for cold start)

    for etype, sub in train_df.groupby("entity_type"):
        sub = sub.sort_values("timestamp")
        trans = {}
        prior = {r: 0 for r in all_resources}
        prev_by_entity = {}
        for eid, resource in zip(sub["entity_id"], sub["resource_accessed"]):
            prior[resource] = prior.get(resource, 0) + 1
            prev = prev_by_entity.get(eid)
            if prev is not None:
                trans.setdefault(prev, {r: 0 for r in all_resources})
                trans[prev][resource] += 1
            prev_by_entity[eid] = resource
        transition_counts[etype] = trans
        resource_prior[etype] = prior

    return {
        "all_resources": all_resources,
        "transition_counts": transition_counts,
        "resource_prior": resource_prior,
    }


def _transition_prob(model, entity_type, prev_resource, resource):
    n_resources = len(model["all_resources"])
    trans = model["transition_counts"].get(entity_type, {})
    if prev_resource is None or prev_resource not in trans:
        prior = model["resource_prior"].get(entity_type, {})
        total = sum(prior.values()) + _PRIOR_SMOOTHING * n_resources
        return (prior.get(resource, 0) + _PRIOR_SMOOTHING) / total
    counts = trans[prev_resource]
    total = sum(counts.values()) + _PRIOR_SMOOTHING * n_resources
    return (counts.get(resource, 0) + _PRIOR_SMOOTHING) / total


def score_sequence_anomaly(feat_df: pd.DataFrame, model: dict) -> np.ndarray:
    """Returns sequence_anomaly_score in [0, 1] for every row: 1 - P(transition)."""
    scores = np.zeros(len(feat_df))
    for i, row in enumerate(feat_df.itertuples()):
        p = _transition_prob(
            model, row.entity_type,
            getattr(row, "prev_resource_accessed", None),
            row.resource_accessed,
        )
        scores[i] = 1.0 - p
    return scores


if __name__ == "__main__":
    df = pd.read_parquet("data/features.parquet")
    model = train_sequence_model(df)
    scores = score_sequence_anomaly(df, model)
    df["sequence_anomaly_score"] = scores
    print("Mean sequence anomaly score, normal:", scores[df["label"] == "normal"].mean())
    print("Mean sequence anomaly score, lateral_movement:",
          scores[df["label"] == "lateral_movement"].mean())
    print("Mean sequence anomaly score, insider_drift:",
          scores[df["label"] == "insider_drift"].mean())
