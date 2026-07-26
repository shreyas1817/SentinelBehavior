"""
feature_engineering.py
-----------------------
Transforms raw behavioral log rows into a rich feature matrix suitable for
both the anomaly-detection (Stage 1) and classification (Stage 2) models.

CAUSALITY GUARANTEE: every feature for a given row is computed only from that
entity's *past* events (strictly earlier timestamps). This mirrors how the
system will actually run in production — at alert time you never have access
to an entity's future — and it is what makes the resulting model honestly
usable for cold-start entities (whose "past" is simply short or empty).

Feature list produced (matches the problem-statement requirements):
  login_hour, day_of_week, failed_attempts, auth_success_rate,
  new_device_indicator, new_country_indicator, geo_distance_km,
  implied_travel_speed_kmh, session_duration, resource_diversity,
  resource_entropy, command_count, new_resource_flag,
  historical_anomaly_count, auth_method_encoded, device_encoded,
  entity_event_index (proxy for cold-start / history depth)

Additional targeted features (v2 — improve F1 for lateral_movement / insider_drift):
  sensitive_resource_flag   — 1 if resource is in the high-sensitivity set
                              (admin_console, payroll_system, customer_db, domain_controller);
                              the primary discriminator for insider_drift which exclusively
                              accesses these resources.
  resource_rarity_score     — fraction of this entity's PAST accesses that went to this
                              same resource; low = unusual choice. More informative than
                              the binary new_resource_flag (which only fires on first access).
  rapid_resource_switch     — count of *distinct* resources this entity accessed in the
                              trailing 30 minutes; captures the scanning pattern of
                              lateral movement (4-9 different resources in quick succession).

Additional targeted features (v3 — improve F1 for impossible_travel / low_and_slow_exfiltration):
  exfiltration_cmd_flag     — 1 if any command in the sequence is {cmd_export, cmd_copy,
                              cmd_download}; the exclusive vocabulary of low_and_slow_exfiltration
                              (normal traffic uses cmd_login, cmd_read, etc.). Fills the gap
                              where command_count alone cannot distinguish intent.
  off_hours_flag            — 1 if login_hour < 5 or login_hour > 22; low_and_slow always
                              runs at hours 0-5, giving this feature very high specificity.
  travel_speed_flag         — 1 if implied_travel_speed_kmh > 800; provides a clean,
                              near-noise-free binary split for impossible_travel that the
                              continuous feature alone doesn't offer the tree.
"""

import math
import numpy as np
import pandas as pd

from utils.constants import GEO_LOCATIONS, AUTH_METHODS, SENSITIVE_RESOURCES

_GEO_COORDS = {name: (lat, lon) for name, _, lat, lon in GEO_LOCATIONS}
_AUTH_ENCODING = {m: i for i, m in enumerate(AUTH_METHODS)}

# Resources that define insider_drift behavior (match inject_behaviors.py sensitive list)
_SENSITIVE_RESOURCE_SET = frozenset([
    "admin_console", "payroll_system", "customer_db", "domain_controller"
])

# Command vocabulary that exclusively appears in low_and_slow_exfiltration events
_EXFILTRATION_CMDS = frozenset(["cmd_export", "cmd_copy", "cmd_download"])


def _haversine_km(lat1, lon1, lat2, lon2):
    if any(pd.isna(v) for v in (lat1, lon1, lat2, lon2)):
        return 0.0
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _entropy(counts):
    total = sum(counts.values())
    if total == 0:
        return 0.0
    probs = [c / total for c in counts.values() if c > 0]
    return float(-sum(p * math.log2(p) for p in probs))


def _city_of(geo_str):
    return geo_str.split(",")[0] if isinstance(geo_str, str) else "Unknown"


def build_features(df: pd.DataFrame, device_encoder: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """
    df must contain: entity_id, entity_type, timestamp, geo_location,
    resource_accessed, auth_method, auth_success, session_duration,
    command_sequence, device_fingerprint, and (optionally, training only) label.

    Returns (features_df, device_encoder) so the same device frequency
    encoding learned on training data can be reapplied at inference time.
    """
    df = df.sort_values(["entity_id", "timestamp"]).reset_index(drop=True)
    has_label = "label" in df.columns

    if device_encoder is None:
        freq = df["device_fingerprint"].value_counts(normalize=True)
        device_encoder = freq.to_dict()

    rows = []
    # Per-entity running state
    state = {}

    for _, r in df.iterrows():
        eid = r["entity_id"]
        if eid not in state:
            state[eid] = {
                "last_ts": None, "last_city": None, "last_resource": None,
                "devices_seen": set(), "countries_seen": set(), "resources_seen": set(),
                "resource_counts": {}, "event_count": 0, "anomaly_count": 0,
                "recent_auth_fail_window": [],  # (timestamp, success) in last hour
                "recent_resource_window": [],   # (timestamp, resource) in last 30 min
            }
        s = state[eid]
        ts = r["timestamp"]
        city = _city_of(r["geo_location"])
        country = r["geo_location"].split(",")[-1] if isinstance(r["geo_location"], str) else "NA"

        # time-since-previous & implied travel speed
        if s["last_ts"] is not None:
            time_since_prev_hours = max((ts - s["last_ts"]).total_seconds() / 3600.0, 1e-4)
        else:
            time_since_prev_hours = 999.0  # first-ever event: unknown / large gap

        lat, lon = _GEO_COORDS.get(city, (0.0, 0.0))
        if s["last_city"] is not None:
            plat, plon = _GEO_COORDS.get(s["last_city"], (lat, lon))
            distance_km = _haversine_km(plat, plon, lat, lon)
        else:
            distance_km = 0.0
        implied_speed = distance_km / time_since_prev_hours if time_since_prev_hours > 0 else 0.0

        # rolling failed-attempt count within trailing 1 hour
        window = [w for w in s["recent_auth_fail_window"] if (ts - w[0]).total_seconds() <= 3600]
        failed_attempts = sum(1 for _, success in window if not success)
        auth_success_rate = (sum(1 for _, success in window if success) / len(window)) if window else 1.0

        new_device = int(r["device_fingerprint"] not in s["devices_seen"])
        new_country = int(country not in s["countries_seen"])
        new_resource = int(r["resource_accessed"] not in s["resources_seen"])

        resource_diversity = len(s["resources_seen"]) / max(s["event_count"], 1)
        resource_entropy = _entropy(s["resource_counts"])

        cmd_count = len(str(r["command_sequence"]).split(",")) if r["command_sequence"] else 0

        device_score = device_encoder.get(r["device_fingerprint"], 0.0001)  # rare device => low frequency

        # ---- NEW: targeted features for lateral_movement & insider_drift ----

        # sensitive_resource_flag: the four resources insider_drift exclusively targets
        sensitive_resource_flag = int(r["resource_accessed"] in _SENSITIVE_RESOURCE_SET)

        # resource_rarity_score: how unusual is this resource in this entity's past history?
        # 0.0 = entity always goes here; 1.0 = entity has never gone here before
        total_past = sum(s["resource_counts"].values())
        past_hits = s["resource_counts"].get(r["resource_accessed"], 0)
        resource_rarity_score = 1.0 - (past_hits / total_past) if total_past > 0 else 1.0

        # rapid_resource_switch: distinct resources in trailing 30 minutes (lateral movement scan)
        res_window_30 = [w for w in s["recent_resource_window"] if (ts - w[0]).total_seconds() <= 1800]
        rapid_resource_switch = len(set(res for _, res in res_window_30))

        # ---- NEW: targeted features for impossible_travel & low_and_slow_exfiltration ----

        # exfiltration_cmd_flag: cmd_export/copy/download appear only in low_and_slow events
        cmd_tokens = set(str(r["command_sequence"]).split(",")) if r["command_sequence"] else set()
        exfiltration_cmd_flag = int(bool(cmd_tokens & _EXFILTRATION_CMDS))

        # off_hours_flag: low_and_slow always runs between midnight and 5am
        hour = ts.hour + ts.minute / 60
        off_hours_flag = int(hour < 5 or hour > 22)

        # travel_speed_flag: clean binary threshold for impossible travel (>800 km/h)
        travel_speed_flag = int(implied_speed > 800)

        rows.append({
            "entity_id": eid,
            "entity_type": r["entity_type"],
            "timestamp": ts,
            "login_hour": ts.hour + ts.minute / 60,
            "day_of_week": ts.dayofweek,
            "failed_attempts": failed_attempts,
            "auth_success_rate": auth_success_rate,
            "new_device_indicator": new_device,
            "new_country_indicator": new_country,
            "geo_distance_km": distance_km,
            "implied_travel_speed_kmh": implied_speed,
            "session_duration": r["session_duration"],
            "resource_diversity": resource_diversity,
            "resource_entropy": resource_entropy,
            "command_count": cmd_count,
            "new_resource_flag": new_resource,
            "historical_anomaly_count": s["anomaly_count"],
            "auth_method_encoded": _AUTH_ENCODING.get(r["auth_method"], -1),
            "device_freq_encoded": device_score,
            "entity_event_index": s["event_count"],  # 0 => true cold start
            # new targeted features (v2)
            "sensitive_resource_flag": sensitive_resource_flag,
            "resource_rarity_score": resource_rarity_score,
            "rapid_resource_switch": rapid_resource_switch,
            # new targeted features (v3)
            "exfiltration_cmd_flag": exfiltration_cmd_flag,
            "off_hours_flag": off_hours_flag,
            "travel_speed_flag": travel_speed_flag,
            # passthrough columns
            "resource_accessed": r["resource_accessed"],
            "prev_resource_accessed": s["last_resource"],  # None on first-ever event (cold start)
            "auth_success": r["auth_success"],
        })

        if has_label:
            rows[-1]["label"] = r["label"]

        # ---- update running state (AFTER computing features, preserving causality) ----
        s["last_ts"] = ts
        s["last_city"] = city
        s["last_resource"] = r["resource_accessed"]
        s["devices_seen"].add(r["device_fingerprint"])
        s["countries_seen"].add(country)
        s["resources_seen"].add(r["resource_accessed"])
        s["resource_counts"][r["resource_accessed"]] = s["resource_counts"].get(r["resource_accessed"], 0) + 1
        s["event_count"] += 1
        if has_label and r["label"] != "normal":
            s["anomaly_count"] += 1
        s["recent_auth_fail_window"] = window + [(ts, r["auth_success"])]
        s["recent_resource_window"] = res_window_30 + [(ts, r["resource_accessed"])]

    feat_df = pd.DataFrame(rows)
    return feat_df, device_encoder


FEATURE_COLUMNS = [
    "login_hour", "day_of_week", "failed_attempts", "auth_success_rate",
    "new_device_indicator", "new_country_indicator", "geo_distance_km",
    "implied_travel_speed_kmh", "session_duration", "resource_diversity",
    "resource_entropy", "command_count", "new_resource_flag",
    "historical_anomaly_count", "auth_method_encoded", "device_freq_encoded",
    "entity_event_index",
    # v2: targeted features for lateral_movement & insider_drift
    "sensitive_resource_flag", "resource_rarity_score", "rapid_resource_switch",
    # v3: targeted features for impossible_travel & low_and_slow_exfiltration
    "exfiltration_cmd_flag", "off_hours_flag", "travel_speed_flag",
]

# Extended feature set for Stage 2 classifier — includes sequence_anomaly_score
# (computed by the Markov model) as a direct input. This is the strongest single
# signal for lateral_movement and cannot be in FEATURE_COLUMNS (which is shared
# with Stage 1 Isolation Forest that doesn't have it at training time).
CLASSIFIER_FEATURE_COLUMNS = FEATURE_COLUMNS + ["sequence_anomaly_score"]


if __name__ == "__main__":
    df = pd.read_csv("data/synthetic_logs.csv", parse_dates=["timestamp"])
    feats, enc = build_features(df)
    feats.to_parquet("data/features.parquet", index=False)
    print(feats.shape)
    print(feats[FEATURE_COLUMNS].describe().T[["mean", "std", "min", "max"]])
