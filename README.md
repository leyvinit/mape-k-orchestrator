# Self-Healing Microservice Orchestrator (MAPE-K)

A graduation thesis project implementing a **self-healing orchestrator** for Kubernetes microservices, built around the **MAPE-K** autonomic computing loop (Monitor – Analyze – Plan – Execute, over a shared Knowledge base). The system watches a live microservice application, detects anomalies using machine learning, and automatically heals affected pods — without human intervention.

**Author:** Hanan Hassan Abdulahi
**Advisor:** Asst. Prof. Mehmet Fatih Mintas
**Institution:** Haliç University, Department of Software Engineering

---

## Overview

Kubernetes can restart a crashed pod, but it has no concept of a pod that is *about to* fail — one whose memory usage is climbing toward an out-of-memory kill, for example. This project closes that gap with three progressively more capable orchestrator versions, each monitoring the [Google Online Boutique](https://github.com/GoogleCloudPlatform/microservices-demo) microservice demo running on Minikube:

| Version | Detection approach | Core idea |
|---|---|---|
| **Reactive** | Autoencoder (PyTorch) | Flags a pod as anomalous when its current metrics don't reconstruct well against a model of "normal" behavior |
| **Predictive** | LSTM (PyTorch) | Forecasts a pod's near-future memory usage and flags it **before** it breaches a danger threshold |
| **Hybrid** | Both, in parallel | Runs reactive and predictive detection side by side, merges and deduplicates their signals, and heals on either (or both) raising an alarm |

All three follow the same MAPE-K cycle: **Monitor** (collect pod metrics) → **Analyze** (run the ML model) → **Plan** (decide an action via rule-based logic) → **Execute** (act on the Kubernetes API) → **Knowledge** (shared state: thresholds, history, pod limits).

## Why this matters

Standard Kubernetes self-healing is reactive by design — a pod has to actually fail a liveness/readiness check before anything happens. This project explores whether lightweight, pod-local ML models can give an orchestrator a head start: catching a slow memory leak or resource exhaustion event while it's still developing, rather than after the pod has already crashed.

The scoped version intentionally simplifies some pieces to fit a single-semester project:
- Rule-based healing instead of a full reinforcement-learning agent
- Simple pod-restart/escalation scripts instead of a full Chaos Mesh fault-injection framework
- Prometheus + Grafana for observability (no ELK stack)
- A Python script calling the Kubernetes API directly, instead of a full custom Kubernetes operator

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   MONITOR   │────▶│   ANALYZE   │────▶│    PLAN     │────▶│   EXECUTE   │
│  (metrics   │     │ (autoencoder│     │ (rule-based │     │ (K8s API:   │
│  collector) │     │  / LSTM)    │     │  decision)  │     │  restart,   │
└─────────────┘     └─────────────┘     └─────────────┘     │  escalate)  │
       ▲                                                     └──────┬──────┘
       │                      KNOWLEDGE                             │
       └──────────────(thresholds, history, pod limits)─────────────┘
```

Metrics also flow out to **Prometheus** via a custom exporter, and are visualized live in **Grafana** — including the orchestrator's internal state machine (Idle → Evaluating → Confirming → Healing), per-pod reconstruction error, and predicted vs. actual memory usage.

## Tech stack

- **Python** — orchestrator logic, ML models, Kubernetes API client
- **PyTorch** — autoencoder (reactive) and LSTM (predictive) models
- **FastAPI** — lightweight internal service endpoints
- **Kubernetes (Minikube)** — target cluster
- **Google Online Boutique** — target microservice application under test
- **Prometheus** — metrics storage and scraping (`prometheus_client` exporter embedded in the orchestrator)
- **Grafana** — live dashboards (orchestrator state, reconstruction error, predicted memory %, healing events)
- **Locust** — load generation for experiments
- Custom pod-kill / memory-stress scripts — fault injection (in place of Chaos Mesh)

## Repository structure

```
.
├── monitor/              # Metrics collection + Prometheus exporter
├── analyze/              # Autoencoder (reactive) and LSTM (predictive) detectors
├── plan/                 # Rule-based healing decision logic
├── execute/              # Kubernetes API actions (restart, escalate)
├── orchestrator_reactive.py
├── orchestrator_predictive.py
├── orchestrator_hybrid.py
├── models/               # Trained model weights
├── data/                 # Training / experiment data and logs
└── docs/                 # Thesis report, diagrams, defense materials
```

*(Adjust the tree above if your actual folder names differ — this is based on the module names referenced throughout the project.)*

## Running it

1. Start Minikube and deploy the Online Boutique demo app.
2. Deploy the `kube-prometheus-stack` (Prometheus + Grafana) via the provided manifests/ServiceMonitor.
3. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the orchestrator of your choice:
   ```bash
   python orchestrator_hybrid.py
   ```
5. Open Grafana to watch live metrics, and use the fault-injection scripts in a separate terminal to simulate a memory spike.

> `DRY_RUN` can be toggled in the orchestrator config to log healing decisions without actually acting on the cluster — useful for safely observing detection behavior first.

## Key findings

- **The 120-second blind spot:** after any pod restart, the LSTM predictor is structurally blind until its rolling input window (12 readings, ~2 minutes) refills — measured consistently across repeated trials.
- **The retraining reversal:** retraining the reactive model to fix unrelated false-positive noise also changed its per-service sensitivity, which indirectly changed how often the predictive model was the first to catch an anomaly independently — a reminder that these two detectors aren't fully independent in practice.
- **Normalizing against the pod's actual Kubernetes memory limit** (rather than the pod's own historical min/max) was essential for the predictive model to generalize to out-of-distribution load — this was a core bug fix during development.

Full methodology, experiment tables, and analysis are in the thesis report under `docs/`.

## Status

This repository represents the final hybrid-version implementation submitted as part of a graduation thesis. See the thesis document for complete details on experimental design, results, and limitations/scope.
