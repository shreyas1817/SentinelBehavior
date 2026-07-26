# SentinelBehavior — AI-Powered Behavioral Anomaly Detection for Cybersecurity

SentinelBehavior is an end-to-end SOC (Security Operations Center) analytics
platform that learns the normal behavioral rhythm of every user, service
account, and edge device in an organization, detects deviations in near
real time, classifies the anomaly into a specific attack pattern, assigns an
explainable 0–100 risk score, and surfaces everything through an
analyst-facing dashboard.

Unlike a static rules engine or a single-snapshot classifier, the system
models **behavior over time** — an entity's habitual login hours, geography,
devices, resources, and command patterns — and flags meaningful deviation
from *that entity's own baseline*, not a population average.

## Why this design

| Challenge (from the problem statement) | How SentinelBehavior addresses it |
|---|---|
| Sequential behavioral data | Features are computed causally over each entity's event **timeline** (rolling failure windows, time-since-last-login, resource-access history) rather than from isolated rows. Attacks themselves are simulated as multi-step sequences (e.g. lateral movement, low-and-slow exfiltration). |
| Extreme class imbalance | Stage 1 (Isolation Forest) is unsupervised and needs no labeled attacks at all. Stage 2 uses `class_weight="balanced_subsample"` and is evaluated with macro-F1, not accuracy, so a 6-row minority class still counts. |
| Concept drift | ~25% of synthetic entities have their login-hour baseline and resource set drift gradually over the 45-day window, and the causal, expanding-window features naturally track a moving baseline instead of a frozen one. |
| Explainability | Every alert carries a plain-language list of top contributing factors (New Device, Impossible Travel Speed, High Failure Count, etc.) and a transparent, inspectable risk-score formula — no black box. |
| Cold-start users/devices | ~10% of entities join in the final third of the simulation with almost no history. The `entity_event_index` feature and a dedicated "Cold-Start Entity" explanation flag make the model's reduced confidence visible rather than hidden. |

## Repository structure

```
├── data/                    synthetic_logs.csv, engineered features, scored alerts
├── generator/
│   ├── generate_profiles.py    per-entity behavioral baseline (habits)
│   └── inject_behaviors.py     timeline simulation + 7 attack-pattern injectors
├── preprocessing/
│   └── feature_engineering.py  causal feature pipeline (17 model features)
├── models/
│   ├── train_detector.py       Stage 1: Isolation Forest anomaly profiler
│   ├── train_classifier.py     Stage 2: Random Forest attack classifier
│   ├── risk_engine.py          explainable 0-100 risk scoring + recommendations
│   └── saved/                  trained model artifacts (.joblib)
├── dashboard/
│   └── app.py                  Streamlit SOC dashboard (6 pages)
├── utils/
│   └── constants.py            shared taxonomy: resources, attacks, risk bands
├── reports/
│   ├── metrics.json             generated evaluation metrics
│   └── technical_report.md      methodology, assumptions, limitations
├── presentation/                architecture diagram + slide assets
├── run.py                       one-command training pipeline
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python run.py                     # generates data, trains both models, scores alerts (~60s)
streamlit run dashboard/app.py    # opens the analyst dashboard
```

`run.py` regenerates everything from scratch (synthetic logs → features →
Stage 1 → Stage 2 → risk scoring) and writes `data/alerts.parquet`, which the
dashboard reads directly — no manual wiring required.

## Attack taxonomy simulated

1. **Brute Force** — repeated failed authentications from a single source in a short window
2. **Impossible Travel** — two geographically incompatible logins minutes apart
3. **Credential Stuffing** — many entities, few source IPs, high failure rate
4. **Lateral Movement** — an entity suddenly accessing resources it has never touched
5. **Device Spoofing** — a login whose device fingerprint contradicts the entity's trusted device set
6. **Low-and-Slow Exfiltration** — gradually increasing off-hours resource access over days
7. **Insider Drift** — slow, ambiguous expansion into sensitive resources over weeks

## Model pipeline

**Stage 1 — Behavior Profiling (Isolation Forest).** Trained unsupervised on
17 causal behavioral features; requires no attack labels, so it is robust to
the extreme rarity of real attacks and generalizes to attack types it has
never seen labeled examples of.

**Stage 2 — Attack Classification (Random Forest, `balanced_subsample`).**
Given a flagged event, predicts which of the 7 attack types (or "normal") it
matches, with class-weighting so 6-example minority classes are not ignored.

**Risk Engine.** Combines model confidence, a rule-based behavioral-severity
score, historical anomaly count, and resource sensitivity into one
transparent weighted score, then maps it to Low / Medium / High / Critical.

## Dashboard pages

- **Overview** — KPIs, risk distribution, attack-type distribution, daily anomaly trend
- **Live Alerts** — sortable, filterable, searchable alert queue ranked by risk
- **Entity Profile** — per-entity login-hour histogram, resource usage, anomaly history
- **Timeline** — stacked attack-type timeline + full incident log
- **Explainability** — per-alert top contributing factors, risk breakdown, recommended action
- **Analytics** — feature importance, correlation heatmap, per-class F1

## Evaluation snapshot (see `reports/metrics.json` for the live run)

- Stage 1 ROC-AUC vs. ground truth: **~0.96**
- Stage 2 macro-F1 across 8 classes (including 6-sample minority classes): **~0.86**
- Alert flag rate: **~1%** of all events, matching the intended extreme-imbalance setting

## Limitations & future work

See `reports/technical_report.md` for a full discussion of current
limitations (synthetic-data reliance, static risk weights, single-session
context window) and planned extensions (streaming/online scoring, graph-based
lateral-movement detection, adaptive risk-weight learning).
