"""
inject_behaviors.py
--------------------
Generates the full synthetic behavioral log dataset.

Design principles (documented assumptions):
  1. Behavior is simulated as a TIMELINE per entity, not independent rows —
     attacks are expressed as sequences (e.g. bursts of failed logins,
     gradually expanding resource access) rather than single flagged events.
  2. Concept drift is modeled explicitly: ~25% of entities have their
     baseline (login hour, resource set) slowly shift over the simulation
     window, the way real job responsibilities and habits evolve.
  3. Cold-start entities join in the final third of the window with almost
     no history before being scored — this is the hardest case for any
     profile-based detector and is deliberately included.
  4. Attacks are rare by construction: ~2-3% of rows carry a non-normal
     label, reflecting real SOC class imbalance.
"""

import ipaddress
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from generator.generate_profiles import generate_profiles
from utils.constants import RESOURCES, AUTH_METHODS, GEO_LOCATIONS


SIM_DAYS = 45
SIM_START = datetime(2025, 1, 1)


def _rand_ip(rng, subnet_seed=None):
    if subnet_seed is not None:
        base = int(ipaddress.IPv4Address(subnet_seed))
        return str(ipaddress.IPv4Address(base + int(rng.integers(0, 5))))
    return str(ipaddress.IPv4Address(int(rng.integers(1, 2**32 - 1))))


def _entity_home_ip(rng, entity_id):
    # deterministic-ish home subnet per entity so "normal" traffic looks stable
    h = abs(hash(entity_id)) % (223 * 256 * 256)
    return str(ipaddress.IPv4Address(16777216 + h))  # starts in 1.0.0.0/8 private-ish range


def _sample_geo(rng, geos):
    loc = geos[rng.integers(0, len(geos))]
    return loc


def _command_sequence(rng, vocab, n=None):
    n = n or rng.integers(2, 6)
    return ",".join(rng.choice(vocab, size=n).tolist())


def _new_row(entity, ts, geo, resource, auth_method, auth_success, session_duration,
             cmd_seq, device, source_ip, label):
    return {
        "entity_id": entity["entity_id"],
        "entity_type": entity["entity_type"],
        "timestamp": ts,
        "source_ip": source_ip,
        "geo_location": f"{geo[0]},{geo[1]}",
        "resource_accessed": resource,
        "auth_method": auth_method,
        "auth_success": auth_success,
        "session_duration": round(max(session_duration, 0.5), 2),
        "command_sequence": cmd_seq,
        "device_fingerprint": device,
        "label": label,
    }


def generate_normal_events(entity, rng, sim_days=SIM_DAYS, drift=False):
    """Generate an entity's normal event timeline, optionally with concept drift."""
    rows = []
    home_ip = _entity_home_ip(rng, entity["entity_id"])
    start_day = entity["join_day_offset"]

    daily_rate = {"user": 6, "service_account": 20, "edge_device": 15}[entity["entity_type"]]

    login_hour_mean = entity["login_hour_mean"]
    resources = list(entity["preferred_resources"])
    weights = list(entity["resource_weights"])

    for day in range(start_day, sim_days):
        # concept drift: gradually shift login hour and occasionally add a new resource
        if drift:
            progress = (day - start_day) / max(sim_days - start_day, 1)
            login_hour_mean = (entity["login_hour_mean"] + progress * 4) % 24
            if day % 10 == 0 and rng.random() < 0.5 and len(resources) < len(RESOURCES):
                candidate = rng.choice([r for r in RESOURCES if r not in resources])
                resources.append(candidate)
                weights = list(np.array(weights + [0.15]) / (sum(weights) + 0.15))

        n_events = rng.poisson(daily_rate)
        for _ in range(n_events):
            hour = np.clip(rng.normal(login_hour_mean, entity["login_hour_std"]), 0, 23.99)
            ts = SIM_START + timedelta(days=day, hours=float(hour), minutes=float(rng.integers(0, 60)))
            geo = _sample_geo(rng, entity["home_geos"])
            resource = rng.choice(resources, p=weights)
            auth_method = rng.choice(entity["preferred_auth"])
            device = rng.choice(entity["trusted_devices"])
            session_duration = max(rng.normal(entity["session_mean"], entity["session_std"]), 1)
            cmd_seq = _command_sequence(rng, entity["command_vocab"])
            rows.append(_new_row(entity, ts, geo, resource, auth_method, True,
                                  session_duration, cmd_seq, device, home_ip, "normal"))
    return rows


# ---------------------------------------------------------------------------
# Attack scenario generators — each returns a list of rows for ONE incident
# ---------------------------------------------------------------------------

def attack_brute_force(entity, rng, day):
    rows = []
    ip = _rand_ip(rng)
    start = SIM_START + timedelta(days=day, hours=float(rng.uniform(0, 23)))
    n_attempts = rng.integers(15, 40)
    for i in range(n_attempts):
        ts = start + timedelta(seconds=int(i * rng.uniform(5, 20)))
        success = i == n_attempts - 1 and rng.random() < 0.3  # rare eventual success
        rows.append(_new_row(entity, ts, entity["home_geos"][0], rng.choice(RESOURCES),
                              "password", success, rng.uniform(0.1, 1), "cmd_login_attempt",
                              f"dev-unknown-{rng.integers(1000,9999)}", ip, "brute_force"))
    return rows


def attack_impossible_travel(entity, rng, day):
    rows = []
    home_ip = _entity_home_ip(rng, entity["entity_id"])
    geo1 = entity["home_geos"][0]
    far_geos = [g for g in GEO_LOCATIONS if g[0] != geo1[0]]
    geo2 = far_geos[rng.integers(0, len(far_geos))]
    t1 = SIM_START + timedelta(days=day, hours=float(rng.uniform(0, 12)))
    t2 = t1 + timedelta(minutes=int(rng.integers(10, 45)))  # implausibly fast
    rows.append(_new_row(entity, t1, geo1, rng.choice(entity["preferred_resources"]),
                          rng.choice(entity["preferred_auth"]), True,
                          rng.uniform(5, 30), "cmd_login", rng.choice(entity["trusted_devices"]),
                          home_ip, "impossible_travel"))
    rows.append(_new_row(entity, t2, geo2, rng.choice(RESOURCES),
                          "password", True, rng.uniform(5, 30), "cmd_login",
                          f"dev-unknown-{rng.integers(1000,9999)}", _rand_ip(rng), "impossible_travel"))
    return rows


def attack_credential_stuffing(entities, rng, day):
    rows = []
    n_ips = rng.integers(2, 4)
    ips = [_rand_ip(rng) for _ in range(n_ips)]
    targets = rng.choice(entities, size=min(len(entities), rng.integers(20, 40)), replace=False)
    start = SIM_START + timedelta(days=day, hours=float(rng.uniform(0, 23)))
    for i, entity in enumerate(targets):
        ip = ips[i % n_ips]
        ts = start + timedelta(seconds=int(i * rng.uniform(2, 8)))
        success = rng.random() < 0.05
        rows.append(_new_row(entity, ts, GEO_LOCATIONS[rng.integers(0, len(GEO_LOCATIONS))],
                              rng.choice(RESOURCES), "password", success,
                              rng.uniform(0.1, 1), "cmd_login_attempt",
                              f"dev-unknown-{rng.integers(1000,9999)}", ip, "credential_stuffing"))
    return rows


def attack_lateral_movement(entity, rng, day):
    rows = []
    home_ip = _entity_home_ip(rng, entity["entity_id"])
    unused = [r for r in RESOURCES if r not in entity["preferred_resources"]]
    # v2: increased sequence length (5-9) to generate more training rows per incident
    sequence = rng.choice(unused, size=min(len(unused), rng.integers(5, 9)), replace=False)
    start = SIM_START + timedelta(days=day, hours=float(rng.uniform(9, 18)))
    for i, resource in enumerate(sequence):
        ts = start + timedelta(minutes=int(i * rng.uniform(3, 12)))
        rows.append(_new_row(entity, ts, entity["home_geos"][0], resource,
                              rng.choice(entity["preferred_auth"]), True,
                              rng.uniform(1, 10), _command_sequence(rng, ["cmd_enum", "cmd_probe", "cmd_scan"]),
                              rng.choice(entity["trusted_devices"]), home_ip, "lateral_movement"))
    return rows


def attack_device_spoofing(entity, rng, day):
    rows = []
    home_ip = _entity_home_ip(rng, entity["entity_id"])
    ts = SIM_START + timedelta(days=day, hours=float(rng.uniform(0, 23)))
    spoofed_device = f"dev-spoof-{rng.integers(100000,999999)}-mismatch"
    rows.append(_new_row(entity, ts, entity["home_geos"][0],
                          rng.choice(entity["preferred_resources"]),
                          rng.choice(entity["preferred_auth"]), True,
                          rng.uniform(5, 30), "cmd_login", spoofed_device, home_ip, "device_spoofing"))
    return rows


def attack_low_and_slow(entity, rng, day):
    rows = []
    home_ip = _entity_home_ip(rng, entity["entity_id"])
    # v3: increased n_days range (8-14) to restore rows lost from RNG shift and add more
    n_days = rng.integers(8, 14)
    resource_pool = list(entity["preferred_resources"]) + [r for r in RESOURCES if r not in entity["preferred_resources"]][:3]
    for d in range(n_days):
        cur_day = day + d
        n_events = 1 + d // 3  # gradually increasing
        for _ in range(n_events):
            hour = rng.uniform(0, 5)  # off-hours
            ts = SIM_START + timedelta(days=cur_day, hours=float(hour))
            resource = resource_pool[min(d, len(resource_pool) - 1)]
            rows.append(_new_row(entity, ts, entity["home_geos"][0], resource,
                                  rng.choice(entity["preferred_auth"]), True,
                                  rng.uniform(20, 60), _command_sequence(rng, ["cmd_export", "cmd_copy", "cmd_download"]),
                                  rng.choice(entity["trusted_devices"]), home_ip, "low_and_slow_exfiltration"))
    return rows


def attack_insider_drift(entity, rng, day):
    rows = []
    home_ip = _entity_home_ip(rng, entity["entity_id"])
    # v2: increased n_days range (12-20) to generate more training rows per incident
    n_days = rng.integers(12, 20)
    sensitive = ["admin_console", "payroll_system", "customer_db", "domain_controller"]
    for d in range(n_days):
        cur_day = day + d
        n_new = min(1 + d // 5, len(sensitive))
        for r in sensitive[:n_new]:
            ts = SIM_START + timedelta(days=cur_day, hours=float(rng.uniform(8, 19)))
            rows.append(_new_row(entity, ts, entity["home_geos"][0], r,
                                  rng.choice(entity["preferred_auth"]), True,
                                  rng.uniform(5, 40), _command_sequence(rng, ["cmd_view", "cmd_query", "cmd_export"]),
                                  rng.choice(entity["trusted_devices"]), home_ip, "insider_drift"))
    return rows


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def generate_dataset(n_entities=350, seed=42, sim_days=SIM_DAYS):
    rng = np.random.default_rng(seed)
    profiles, _ = generate_profiles(n_entities=n_entities, seed=seed)

    # Mark ~25% of entities for concept drift, ~10% as cold-start (join late)
    profiles = list(profiles)
    n_cold_start = max(1, int(0.10 * len(profiles)))
    cold_start_idx = set(rng.choice(len(profiles), size=n_cold_start, replace=False).tolist())
    for idx in cold_start_idx:
        profiles[idx]["join_day_offset"] = int(rng.integers(sim_days - 8, sim_days - 2))

    drift_idx = set(rng.choice(len(profiles), size=int(0.25 * len(profiles)), replace=False).tolist())

    all_rows = []
    for i, entity in enumerate(profiles):
        all_rows.extend(generate_normal_events(entity, rng, sim_days=sim_days, drift=(i in drift_idx)))

    # Choose victim entities for single-entity attacks (avoid brand-new cold-start for some, include a few for realism)
    user_like = [p for p in profiles if p["entity_type"] == "user"]

    def pick(k):
        return list(rng.choice(user_like, size=min(k, len(user_like)), replace=False))

    for entity in pick(8):
        all_rows.extend(attack_brute_force(entity, rng, day=int(rng.integers(5, sim_days - 1))))
    for entity in pick(14):  # v3: increased from 6 to raise impossible_travel support (2 rows/incident → 28 total)
        all_rows.extend(attack_impossible_travel(entity, rng, day=int(rng.integers(5, sim_days - 1))))
    for _ in range(3):
        all_rows.extend(attack_credential_stuffing(user_like, rng, day=int(rng.integers(5, sim_days - 1))))
    for entity in pick(10):  # v2: increased from 6 to raise lateral_movement support
        all_rows.extend(attack_lateral_movement(entity, rng, day=int(rng.integers(5, sim_days - 1))))
    for entity in pick(6):
        all_rows.extend(attack_device_spoofing(entity, rng, day=int(rng.integers(5, sim_days - 1))))
    for entity in pick(9):  # v3: increased from 5 to raise low_and_slow support
        all_rows.extend(attack_low_and_slow(entity, rng, day=int(rng.integers(5, sim_days - 16))))
    for entity in pick(8):  # v2: increased from 5 to raise insider_drift support
        all_rows.extend(attack_insider_drift(entity, rng, day=int(rng.integers(5, sim_days - 20))))

    # Also inject a couple of attacks specifically on cold-start entities (hardest case)
    cold_start_entities = [profiles[i] for i in cold_start_idx if profiles[i]["entity_type"] == "user"]
    for entity in cold_start_entities[:3]:
        all_rows.extend(attack_brute_force(entity, rng, day=min(sim_days - 1, entity["join_day_offset"] + 1)))

    df = pd.DataFrame(all_rows)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(df.shape)
    print(df["label"].value_counts())
    df.to_csv("data/synthetic_logs.csv", index=False)
