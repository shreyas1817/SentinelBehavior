"""
Shared constants used across the SentinelBehavior platform.
"""

RESOURCES = [
    "email_server", "file_share_hr", "file_share_finance", "file_share_engineering",
    "crm_system", "erp_system", "source_code_repo", "payroll_system",
    "customer_db", "admin_console", "vpn_gateway", "backup_server",
    "billing_portal", "internal_wiki", "cloud_storage", "domain_controller",
]

SENSITIVE_RESOURCES = {
    "admin_console": 1.0, "domain_controller": 1.0, "payroll_system": 0.9,
    "customer_db": 0.85, "backup_server": 0.8, "source_code_repo": 0.75,
    "billing_portal": 0.6, "erp_system": 0.5, "crm_system": 0.4,
    "file_share_finance": 0.55, "file_share_hr": 0.5, "file_share_engineering": 0.35,
    "vpn_gateway": 0.45, "cloud_storage": 0.3, "internal_wiki": 0.15,
    "email_server": 0.2,
}

AUTH_METHODS = ["password", "sso", "mfa_push", "mfa_otp", "api_key", "certificate"]

DEVICE_POOL_SIZE = 400

GEO_LOCATIONS = [
    ("Bengaluru", "IN", 12.9716, 77.5946), ("Mumbai", "IN", 19.0760, 72.8777),
    ("Delhi", "IN", 28.6139, 77.2090), ("Hyderabad", "IN", 17.3850, 78.4867),
    ("Chennai", "IN", 13.0827, 80.2707), ("Pune", "IN", 18.5204, 73.8567),
    ("Singapore", "SG", 1.3521, 103.8198), ("London", "GB", 51.5074, -0.1278),
    ("New York", "US", 40.7128, -74.0060), ("San Francisco", "US", 37.7749, -122.4194),
    ("Frankfurt", "DE", 50.1109, 8.6821), ("Tokyo", "JP", 35.6762, 139.6503),
    ("Sydney", "AU", -33.8688, 151.2093), ("Sao Paulo", "BR", -23.5505, -46.6333),
    ("Moscow", "RU", 55.7558, 37.6173), ("Lagos", "NG", 6.5244, 3.3792),
    ("Toronto", "CA", 43.6532, -79.3832), ("Dubai", "AE", 25.2048, 55.2708),
]

ENTITY_TYPES = ["user", "service_account", "edge_device"]

ATTACK_TYPES = [
    "normal",
    "brute_force",
    "impossible_travel",
    "credential_stuffing",
    "lateral_movement",
    "device_spoofing",
    "low_and_slow_exfiltration",
    "insider_drift",
]

RECOMMENDED_ACTIONS = {
    "brute_force": "Lock account and force password reset",
    "impossible_travel": "Require step-up MFA and verify travel",
    "credential_stuffing": "Reset credentials and enable rate limiting",
    "lateral_movement": "Isolate entity and review resource ACLs",
    "device_spoofing": "Quarantine endpoint and verify device identity",
    "low_and_slow_exfiltration": "Monitor closely and restrict data egress",
    "insider_drift": "Escalate to analyst for manual investigation",
    "normal": "No action required",
}

RISK_LEVELS = [(0, 30, "Low"), (30, 60, "Medium"), (60, 85, "High"), (85, 101, "Critical")]


def risk_level_from_score(score: float) -> str:
    for lo, hi, label in RISK_LEVELS:
        if lo <= score < hi:
            return label
    return "Critical"
