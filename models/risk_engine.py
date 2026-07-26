"""
risk_engine.py
--------------
Turns raw model outputs (anomaly score, predicted attack class + confidence,
sequence-transition anomaly) into an interpretable, analyst-facing risk
score (0-100), a risk level (Low/Medium/High/Critical), a human-readable
list of contributing factors, and a recommended next action.

The score is a transparent weighted combination rather than a black box:

    risk = 100 * ( w1*model_confidence
                 + w2*behavior_severity
                 + w3*sequence_anomaly
                 + w4*historical_anomaly_factor
                 + w5*resource_sensitivity )

Every term is independently inspectable, which is what "explainable risk
score" means in a SOC context — an analyst can see exactly which factor
pushed a score into the Critical band. `sequence_anomaly` comes from the
first-order Markov resource-transition model (see sequence_model.py) and is
what makes the score sensitive to an entity's *sequence* of behavior, not
just its current snapshot.
"""

import numpy as np
import pandas as pd

from utils.constants import SENSITIVE_RESOURCES, RECOMMENDED_ACTIONS, risk_level_from_score

WEIGHTS = {
    "model_confidence": 0.30,
    "behavior_severity": 0.22,
    "sequence_anomaly": 0.15,
    "historical_anomalies": 0.18,
    "resource_sensitivity": 0.15,
}


def _behavior_severity(row):
    """Rule-based severity score (0-1) from raw behavioral signals — independent
    of the ML models, so it acts as a sanity check / secondary signal fused
    into the final score."""
    severity = 0.0
    severity += 0.30 * min(row.get("failed_attempts", 0) / 10, 1.0)
    severity += 0.20 * row.get("new_device_indicator", 0)
    severity += 0.20 * row.get("new_country_indicator", 0)
    severity += 0.15 * min(row.get("implied_travel_speed_kmh", 0) / 900, 1.0)  # >900km/h ~ impossible
    severity += 0.15 * row.get("new_resource_flag", 0)
    return min(severity, 1.0)


def _historical_factor(row):
    return min(row.get("historical_anomaly_count", 0) / 5.0, 1.0)


def _resource_sensitivity(row):
    return SENSITIVE_RESOURCES.get(row.get("resource_accessed", ""), 0.2)


def compute_risk_score(row, model_confidence: float, sequence_anomaly: float = 0.0) -> dict:
    behavior_severity = _behavior_severity(row)
    historical_factor = _historical_factor(row)
    resource_sensitivity = _resource_sensitivity(row)
    sequence_anomaly = float(np.clip(sequence_anomaly, 0.0, 1.0))

    score01 = (
        WEIGHTS["model_confidence"] * model_confidence
        + WEIGHTS["behavior_severity"] * behavior_severity
        + WEIGHTS["sequence_anomaly"] * sequence_anomaly
        + WEIGHTS["historical_anomalies"] * historical_factor
        + WEIGHTS["resource_sensitivity"] * resource_sensitivity
    )
    score = round(100 * score01, 1)
    level = risk_level_from_score(score)

    return {
        "risk_score": score,
        "risk_level": level,
        "components": {
            "model_confidence": round(model_confidence, 3),
            "behavior_severity": round(behavior_severity, 3),
            "sequence_anomaly": round(sequence_anomaly, 3),
            "historical_anomalies": round(historical_factor, 3),
            "resource_sensitivity": round(resource_sensitivity, 3),
        },
    }


def explain_alert(row, predicted_label: str, sequence_anomaly: float = 0.0) -> dict:
    """Produce the top contributing features (in plain language) and the
    recommended analyst action for a single alert row."""
    reasons = []
    if row.get("new_country_indicator", 0):
        reasons.append(("New Country", 0.9))
    if row.get("new_device_indicator", 0):
        reasons.append(("New Device", 0.85))
    if row.get("failed_attempts", 0) >= 3:
        reasons.append((f"High Failure Count ({int(row['failed_attempts'])})", 0.8))
    if row.get("implied_travel_speed_kmh", 0) > 900:
        reasons.append(("Impossible Travel Speed", 0.95))
    if sequence_anomaly >= 0.6:
        reasons.append(("Unusual Resource Access Sequence", 0.7 + 0.2 * sequence_anomaly))
    if row.get("resource_accessed") in SENSITIVE_RESOURCES and SENSITIVE_RESOURCES[row["resource_accessed"]] >= 0.7:
        reasons.append((f"Sensitive Resource: {row['resource_accessed']}", 0.75))
    if row.get("new_resource_flag", 0):
        reasons.append(("New Resource Never Accessed Before", 0.6))
    hour = row.get("login_hour", 12)
    if hour < 5 or hour > 22:
        reasons.append(("Off-Hours Login", 0.55))
    if row.get("historical_anomaly_count", 0) >= 2:
        reasons.append((f"Repeat Offender ({int(row['historical_anomaly_count'])} prior anomalies)", 0.65))
    if row.get("entity_event_index", 99) < 3:
        reasons.append(("Cold-Start Entity (limited history)", 0.4))

    reasons = sorted(reasons, key=lambda x: -x[1])[:5]
    if not reasons:
        reasons = [("Statistical deviation from entity baseline", 0.5)]

    return {
        "top_reasons": [r[0] for r in reasons],
        "recommended_action": RECOMMENDED_ACTIONS.get(predicted_label, "Review manually"),
    }


def score_batch(feat_df: pd.DataFrame, anomaly_score: np.ndarray, predicted_labels, predicted_proba,
                 sequence_anomaly_score: np.ndarray | None = None) -> pd.DataFrame:
    """Vectorized-ish batch scoring used by the training pipeline and dashboard."""
    if sequence_anomaly_score is None:
        sequence_anomaly_score = np.zeros(len(feat_df))
    out_rows = []
    for i, (_, row) in enumerate(feat_df.iterrows()):
        confidence = float(predicted_proba[i]) if predicted_proba is not None else float(anomaly_score[i])
        seq_score = float(sequence_anomaly_score[i])
        risk = compute_risk_score(row, model_confidence=max(confidence, float(anomaly_score[i])),
                                   sequence_anomaly=seq_score)
        explanation = explain_alert(row, predicted_labels[i], sequence_anomaly=seq_score)
        out_rows.append({**risk, **explanation, "predicted_label": predicted_labels[i]})
    return pd.DataFrame(out_rows)
