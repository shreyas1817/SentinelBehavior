# SentinelBehavior: AI-Powered Behavioral Anomaly Detection for Cybersecurity
### Technical Report

---

## 1. Problem Framing

Traditional intrusion-detection approaches often evaluate each login or
access event in isolation against fixed thresholds. This fails on modern
attacks precisely because the individual events look legitimate — a valid
password, a real resource, a plausible session length. What is actually
anomalous is the *sequence* and the *deviation from an entity's own habits*.
SentinelBehavior treats every user, service account, and edge device as
having its own evolving behavioral fingerprint, and scores each new event
against that fingerprint rather than a global norm.

## 2. Assumptions

- **Behavioral stability over short windows.** An entity's habits (login
  hours, geography, devices, resource set) are assumed to be locally stable
  but may drift over weeks — this is why concept drift is modeled explicitly
  rather than assumed away.
- **Labels are a training-only convenience.** In production, ground-truth
  attack labels do not exist at ingestion time. The synthetic generator
  retains them only so Stage 2 and the evaluation metrics have something to
  learn from and compare against; Stage 1 never sees them.
- **Causality is non-negotiable.** Every feature is computed from an
  entity's *past* events only. This is what makes cold-start performance
  and concept-drift handling honest — the model literally has no more
  information at training time than it would at serving time.
- **A single organization's log schema.** The schema (entity_id, entity_type,
  timestamp, source_ip, geo_location, resource_accessed, auth_method,
  session_duration, command_sequence, device_fingerprint) is assumed
  sufficient; real deployments would enrich this with EDR/IAM telemetry.

## 3. Synthetic Data Methodology

`generator/generate_profiles.py` creates 350 entities (≈80% users, 12%
service accounts, 8% edge devices), each with a distinct behavioral profile:
home geography, login-hour distribution, preferred resources (with Dirichlet
access weights), preferred auth methods, trusted devices, session-duration
distribution, and a small command vocabulary.

`generator/inject_behaviors.py` simulates a 45-day timeline of events per
entity from that profile, then injects seven attack patterns as realistic
*sequences* rather than single rows (see README for the full taxonomy).
Three deliberate design choices stress-test the exact challenges called out
in the problem statement:

- **Concept drift** — 25% of entities have their login-hour baseline and
  resource set gradually shift over the simulation window.
- **Cold start** — 10% of entities join in the final third of the window,
  so they are scored with almost no history.
- **Extreme imbalance** — attacks are injected sparingly (≈0.65% of the
  108K generated events), matching real SOC alert rarity.

## 4. Feature Engineering

`preprocessing/feature_engineering.py` computes 17 features per event,
maintaining running per-entity state (devices seen, countries seen,
resources seen, resource-access counts, a trailing 1-hour auth-failure
window) and updating that state *after* each row's features are computed —
guaranteeing no future leakage. Highlights:

- `implied_travel_speed_kmh` — haversine distance from the previous login's
  geography divided by elapsed time, the direct signal for impossible travel.
- `resource_entropy` / `resource_diversity` — Shannon entropy and distinct-
  resource ratio over the entity's access history, sensitive to lateral
  movement and exfiltration-style resource sprawl.
- `historical_anomaly_count` and `entity_event_index` — give the model an
  explicit signal for "repeat offender" and "brand-new entity" respectively.

## 5. Model Pipeline & Metrics

**Baseline — Statistical Profiler.** A deliberately simple per-entity
z-score model over four core features (login hour, session duration,
resource diversity, failed attempts), falling back to a population-level
baseline for cold-start entities. This exists both as a literal statistical
baseline profiling model and as an honest comparison point for Stage 1:

- **ROC-AUC: 0.883**

**Stage 1 — Isolation Forest** (300 trees, contamination=1%) trained on the
full feature matrix, unsupervised. On the held-out ground truth:

- **ROC-AUC: 0.958** — a meaningful improvement over the 0.883 statistical
  baseline, justifying the move from a naive per-feature threshold to a
  full multivariate anomaly model.
- Flag rate: 1.00% of events (calibrated to the intended extreme-imbalance regime)

**Sequence-Aware Model — Resource-Transition Markov Chain.** A first-order
Markov model of P(resource_t | resource_{t-1}) learned per entity_type from
normal traffic, scoring every event by how unlikely its specific transition
is. This is the component that explicitly targets "sequential behavioral
data" rather than isolated-row detection:

- **Standalone ROC-AUC: 0.730**
- Mean anomaly score on normal traffic: 0.740 vs. **0.967 on lateral
  movement** — the gap is what actually matters here: lateral movement is
  defined by resource *sequences* the entity has never made, and this is the
  one signal in the system built specifically to catch that pattern rather
  than relying on Stage 1's point-in-time view.
- This score also feeds into the risk engine (`sequence_anomaly` component,
  weight 0.15) and surfaces to analysts as an explicit "Unusual Resource
  Access Sequence" reason when triggered.

**Stage 2 — Random Forest** (400 trees, `class_weight="balanced_subsample"`,
stratified 75/25 split) classifying flagged events into 7 attack types + normal:

- **Macro F1: 0.865** (treats all 8 classes, including 6-example minority
  classes, equally)
- **Weighted F1: 0.998**

Top feature importances: `session_duration`, `login_hour`,
`historical_anomaly_count`, `command_count`, `device_freq_encoded`,
`resource_diversity`, `failed_attempts`, `new_resource_flag` — a sensible mix
of behavioral, historical, and device-trust signals rather than any single
dominant feature.

## 5b. Concept Drift Monitoring

`models/drift_monitor.py` computes the **Population Stability Index (PSI)**
— the standard industry metric for "has this distribution moved since our
baseline?" — both at the population level (every model feature, in rolling
7-day windows against the first 10 days) and at the per-entity level
(login_hour specifically, since that is what the generator deliberately
drifts for 25% of entities).

Results from the current run:
- **Population level:** of 85 (feature, window) pairs evaluated, 70 were
  stable, 3 showed moderate drift, and 12 showed significant drift — nearly
  all of the significant hits were on `entity_event_index` and
  `resource_diversity`, which are *expected* to trend upward over time by
  construction (more history accumulates; diversity ratios shift as more
  resources get touched). The genuinely behavior-sensitive features
  (login_hour, session_duration) stayed stable at the population level,
  which is the correct result — drift in this simulation is concentrated in
  a subset of entities, not the whole population.
- **Entity level:** a large share of individual entities show at least
  moderate PSI on login_hour. This is a known limitation of PSI at small
  sample sizes (tens of events per window, not thousands) — per-entity PSI
  is treated as a **prioritization heuristic for analysts**, not a hard
  retraining trigger; the population-level report is the primary signal for
  "should Stage 1/Stage 2 be retrained now."
- **Recommended operational use:** retrain Stage 1 and Stage 2 when the
  population report shows significant drift on a genuinely behavioral
  feature (not the structurally-trending ones), and use the per-entity
  report to prioritize which entities an analyst should sanity-check first.

## 6. Explainability & Risk Scoring

`models/risk_engine.py` computes a transparent weighted score:

```
risk = 100 * (0.30·model_confidence + 0.22·behavior_severity
            + 0.15·sequence_anomaly + 0.18·historical_anomaly_factor
            + 0.15·resource_sensitivity)
```

`behavior_severity` is itself a rule-based (non-ML) score built from failed
attempts, new device/country/resource flags, and implied travel speed — a
deliberate secondary, human-auditable signal fused alongside the ML
confidence, so the score is never solely a black-box output. Each alert also
carries a ranked, plain-language list of the top contributing factors (e.g.
"New Country", "High Failure Count (7)", "Cold-Start Entity") and a mapped
recommended analyst action (e.g. brute force → lock account; impossible
travel → require MFA).

## 7. Dashboard

A six-page Streamlit application (`dashboard/app.py`): Overview, Live
Alerts, Entity Profile, Timeline, Explainability, and Analytics — covering
KPIs, a sortable/filterable alert queue, per-entity history, attack
timelines, per-alert explanations, and model-level diagnostics (feature
importance, correlation heatmap, per-class F1).

## 8. Limitations

- **Synthetic-data reliance.** Real attacker behavior is more adversarial and
  evasive than the generator's fixed attack templates; a production system
  needs continual retraining against real incident data.
- **Static risk weights.** The four risk-engine weights are fixed by design
  choice, not learned. A future version could calibrate them against
  analyst feedback (confirmed/dismissed alerts).
- **Batch, not streaming.** The current pipeline scores a completed dataset;
  a production deployment would need an online/streaming feature store to
  maintain per-entity state incrementally.
- **Single-organization scope.** Cross-organization or cross-tenant baseline
  sharing (useful for brand-new service accounts) is not modeled.

## 9. Future Work

- Online/streaming feature computation (Kafka/Flink) so state updates
  incrementally instead of via batch recomputation.
- Graph-based modeling of resource-access sequences for stronger lateral-
  movement detection (entities as nodes, resources as edges over time).
- Feedback-driven risk-weight calibration using analyst triage outcomes.
- Sequence models (e.g. LSTM/Transformer over event embeddings) as a
  complementary Stage 1 to Isolation Forest, particularly for low-and-slow
  and insider-drift patterns that unfold over many days.
- Federated or population-level cold-start priors (e.g. role-based baseline
  behavior) to reduce false positives for genuinely new entities.
