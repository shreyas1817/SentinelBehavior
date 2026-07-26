"""
drift_monitor.py
-----------------
Explicitly detects concept drift — the challenge calls this out by name, and
it is not enough to simply simulate drifting entities in the data; the
system needs a component that actually NOTICES when a feature's distribution
has moved and says so.

Method: Population Stability Index (PSI), the standard industry metric for
this exact question ("has the population's distribution shifted since we
established our baseline?"), computed per feature between an early baseline
window and each subsequent time window.

    PSI = sum_i (actual_i - expected_i) * ln(actual_i / expected_i)

Rule of thumb (used here): PSI < 0.1 -> no significant drift,
0.1-0.25 -> moderate drift (worth watching), > 0.25 -> significant drift
(recommend retraining Stage 1 / Stage 2 on recent data).

This is run both globally (population-level, catches organization-wide shift)
and per-entity for the subset of entities we know were built with a drifting
profile, so the technical report can honestly show the detector catching
the drift that was actually injected.
"""

import numpy as np
import pandas as pd

from preprocessing.feature_engineering import FEATURE_COLUMNS

PSI_BINS = 10
PSI_WATCH_THRESHOLD = 0.10
PSI_SIGNIFICANT_THRESHOLD = 0.25


def _psi(expected: np.ndarray, actual: np.ndarray, bins=PSI_BINS) -> float:
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    if len(expected) < 10 or len(actual) < 10:
        return 0.0
    breakpoints = np.quantile(expected, np.linspace(0, 1, bins + 1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 3:
        return 0.0

    e_counts, _ = np.histogram(expected, bins=breakpoints)
    a_counts, _ = np.histogram(actual, bins=breakpoints)
    e_pct = e_counts / max(e_counts.sum(), 1) + 1e-6
    a_pct = a_counts / max(a_counts.sum(), 1) + 1e-6
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def population_drift_report(df: pd.DataFrame, baseline_days: int = 10, window_days: int = 7) -> pd.DataFrame:
    """
    Splits the timeline into an early baseline window and subsequent rolling
    windows, and computes PSI per feature per window against that baseline.
    """
    df = df.copy()
    df["day"] = (df["timestamp"] - df["timestamp"].min()).dt.days
    baseline = df[df["day"] < baseline_days]
    max_day = int(df["day"].max())

    rows = []
    for start in range(baseline_days, max_day, window_days):
        window = df[(df["day"] >= start) & (df["day"] < start + window_days)]
        if len(window) < 20:
            continue
        for feat in FEATURE_COLUMNS:
            psi = _psi(baseline[feat].values.astype(float), window[feat].values.astype(float))
            rows.append({
                "window_start_day": start,
                "window_end_day": start + window_days,
                "feature": feat,
                "psi": round(psi, 4),
                "status": (
                    "significant_drift" if psi > PSI_SIGNIFICANT_THRESHOLD
                    else "moderate_drift" if psi > PSI_WATCH_THRESHOLD
                    else "stable"
                ),
            })
    return pd.DataFrame(rows)


def entity_drift_flags(df: pd.DataFrame, baseline_days: int = 10) -> pd.DataFrame:
    """Per-entity PSI on login_hour (the feature we deliberately drift in the
    generator), so we can show the monitor actually flags the drifting
    entities rather than only reporting an aggregate number.

    NOTE ON SAMPLE SIZE: per-entity PSI is computed over far fewer samples
    (tens, not thousands) than the population-level report, so it is
    inherently noisier — the same tiered thresholds are used here as a
    secondary, lower-confidence diagnostic. Analysts should treat the
    population-level report as the primary retraining trigger and use this
    per-entity view only to prioritize which entities to inspect first.
    """
    df = df.copy()
    df["day"] = (df["timestamp"] - df["timestamp"].min()).dt.days
    baseline_cutoff = df["day"].min() + baseline_days
    rows = []
    for eid, sub in df.groupby("entity_id"):
        early = sub[sub["day"] < baseline_cutoff]["login_hour"].values.astype(float)
        late = sub[sub["day"] >= sub["day"].max() - baseline_days]["login_hour"].values.astype(float)
        if len(early) < 30 or len(late) < 30:
            continue  # not enough samples on either side for a stable PSI estimate
        psi = _psi(early, late)
        status = (
            "significant_drift" if psi > PSI_SIGNIFICANT_THRESHOLD
            else "moderate_drift" if psi > PSI_WATCH_THRESHOLD
            else "stable"
        )
        rows.append({"entity_id": eid, "login_hour_psi": round(psi, 4), "status": status})
    return pd.DataFrame(rows).sort_values("login_hour_psi", ascending=False)


if __name__ == "__main__":
    feat_df = pd.read_parquet("data/features.parquet")
    pop_report = population_drift_report(feat_df)
    pop_report.to_csv("reports/drift_population_report.csv", index=False)
    print(f"Population drift report: {len(pop_report)} rows written to reports/drift_population_report.csv")
    print(pop_report[pop_report["status"] != "stable"].head(10).to_string())

    ent_report = entity_drift_flags(feat_df)
    ent_report.to_csv("reports/drift_entity_report.csv", index=False)
    n_significant = (ent_report["status"] == "significant_drift").sum()
    n_moderate = (ent_report["status"] == "moderate_drift").sum()
    print(f"\nEntity-level drift: {n_significant} entities with significant drift, "
          f"{n_moderate} with moderate drift, out of {len(ent_report)} scored "
          f"(login_hour PSI, tiered at {PSI_WATCH_THRESHOLD}/{PSI_SIGNIFICANT_THRESHOLD})")
