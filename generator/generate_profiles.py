"""
generate_profiles.py
---------------------
Builds a realistic behavioral profile for every entity (user, service account,
or edge device) in the simulated organization. Each profile encodes the habits
that "normal" behavior for that entity will be sampled from: login hours,
home geography, preferred resources, preferred auth methods, trusted devices,
typical session duration, and a small vocabulary of commands it usually runs.

These profiles are the ground truth against which anomalies are later
measured — an alert is fundamentally a deviation from an entity's own profile,
not from a global population average.
"""

import random
import numpy as np
import pandas as pd

from utils.constants import RESOURCES, AUTH_METHODS, GEO_LOCATIONS, ENTITY_TYPES, DEVICE_POOL_SIZE


def _make_device_pool(rng, size=DEVICE_POOL_SIZE):
    return [f"dev-{rng.integers(100000, 999999)}-{i}" for i in range(size)]


def generate_profiles(n_entities=350, seed=42):
    """
    Returns a list of profile dicts, one per entity.

    Roughly 80% users, 12% service accounts, 8% edge devices — mirroring a
    typical mid-size org's identity population.
    """
    rng = np.random.default_rng(seed)
    random.seed(seed)
    device_pool = _make_device_pool(rng)

    profiles = []
    type_weights = [0.80, 0.12, 0.08]

    for i in range(n_entities):
        entity_type = rng.choice(ENTITY_TYPES, p=type_weights)
        entity_id = f"{entity_type[:3]}_{i:04d}"

        # Home geography: entities usually operate from 1-2 nearby locations
        home_geo_count = 1 if entity_type != "user" else rng.integers(1, 3)
        home_geos = random.sample(GEO_LOCATIONS, k=home_geo_count)

        # Typical login hour center (service accounts/devices often run off-hours or 24/7)
        if entity_type == "service_account":
            login_hour_mean = rng.uniform(0, 24)  # can run any time
            login_hour_std = rng.uniform(4, 8)
        elif entity_type == "edge_device":
            login_hour_mean = rng.uniform(0, 24)
            login_hour_std = rng.uniform(6, 10)
        else:
            login_hour_mean = rng.normal(13, 2.5)  # office-hours-ish
            login_hour_std = rng.uniform(2.0, 3.5)

        # Preferred resources: each entity regularly touches a small subset
        n_pref_resources = rng.integers(2, 6)
        preferred_resources = list(rng.choice(RESOURCES, size=n_pref_resources, replace=False))
        resource_weights = rng.dirichlet(np.ones(n_pref_resources)).tolist()

        # Preferred auth methods (usually 1-2 dominant methods)
        n_auth = rng.integers(1, 3)
        preferred_auth = list(rng.choice(AUTH_METHODS, size=n_auth, replace=False))

        # Trusted devices: small fixed set per entity
        n_devices = 1 if entity_type == "edge_device" else rng.integers(1, 3)
        trusted_devices = random.sample(device_pool, k=n_devices)

        # Session duration habits (minutes)
        session_mean = rng.uniform(8, 90)
        session_std = session_mean * 0.3

        # Small command vocabulary this entity typically issues
        command_vocab_size = rng.integers(3, 9)
        command_vocab = [f"cmd_{c}" for c in rng.choice(50, size=command_vocab_size, replace=False)]

        profiles.append({
            "entity_id": entity_id,
            "entity_type": entity_type,
            "home_geos": home_geos,
            "login_hour_mean": float(login_hour_mean % 24),
            "login_hour_std": float(login_hour_std),
            "preferred_resources": preferred_resources,
            "resource_weights": resource_weights,
            "preferred_auth": preferred_auth,
            "trusted_devices": trusted_devices,
            "session_mean": float(session_mean),
            "session_std": float(session_std),
            "command_vocab": command_vocab,
            "join_day_offset": int(rng.integers(0, 5)),  # most entities exist from day 0
        })

    return profiles, device_pool


if __name__ == "__main__":
    profiles, _ = generate_profiles()
    print(f"Generated {len(profiles)} entity profiles")
    print(profiles[0])
