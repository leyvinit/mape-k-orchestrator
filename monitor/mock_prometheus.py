# monitor/mock_prometheus.py
# This is a FAKE Prometheus server that runs on your laptop.
# It returns made-up metric data so we can test collector.py
# without needing a real Kubernetes cluster.
#
# Think of it as a "stunt double" for the real Prometheus.
# It looks exactly the same from the outside, so collector.py
# cannot tell the difference.

import random
from datetime import datetime
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import uvicorn

app = FastAPI()

# ─────────────────────────────────────────────
# FAKE PODS
# These represent the microservices in Google Online Boutique
# In real Kubernetes these would be actual running pods
# ─────────────────────────────────────────────

FAKE_PODS = [
    "frontend",
    "cartservice",
    "productcatalogservice",
    "currencyservice",
    "paymentservice",
    "shippingservice",
    "emailservice",
    "checkoutservice",
    "recommendationservice",
    "adservice",
]

# ─────────────────────────────────────────────
# HELPER FUNCTION
# ─────────────────────────────────────────────

def make_metric_response(pod_values):
    """
    Builds a response that looks exactly like real Prometheus output.
    
    Real Prometheus always returns JSON in this exact format:
    {
        "status": "success",
        "data": {
            "result": [
                {
                    "metric": {"pod": "frontend", "namespace": "default"},
                    "value": [timestamp, "0.05"]
                },
                ...
            ]
        }
    }
    We copy this format exactly so collector.py is fooled.
    """
    timestamp = datetime.now().timestamp()
    
    result = []
    for pod, value in pod_values.items():
        result.append({
            "metric": {
                "pod": pod,
                "namespace": "default"
            },
            "value": [timestamp, str(value)]
        })
    
    return {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": result
        }
    }


# ─────────────────────────────────────────────
# THE FAKE PROMETHEUS ENDPOINT
# collector.py calls /api/v1/query with a PromQL query
# We read the query and return matching fake data
# ─────────────────────────────────────────────

@app.get("/api/v1/query")
def fake_query(query: str):
    """
    This function runs every time collector.py asks for metrics.
    We look at what metric is being asked for and return
    realistic fake numbers for each pod.
    """

    # CPU usage — normally between 0.01 and 0.3 (1% to 30%)
    if "cpu" in query:
        pod_values = {
            pod: round(random.uniform(0.01, 0.30), 4)
            for pod in FAKE_PODS
        }
        pod_values["frontend"] = 9.99
        

    # Memory usage — normally between 50MB and 200MB (in bytes)
    elif "memory" in query:
        pod_values = {
            pod: round(random.uniform(50_000_000, 200_000_000), 0)
            for pod in FAKE_PODS
        }

    # HTTP error rate — normally very low, between 0 and 0.02
    elif "5.." in query:
        pod_values = {
            pod: round(random.uniform(0.0, 0.02), 4)
            for pod in FAKE_PODS
        }

    # HTTP request rate — normally between 1 and 50 requests/sec
    elif "http_requests" in query:
        pod_values = {
            pod: round(random.uniform(1.0, 50.0), 2)
            for pod in FAKE_PODS
        }

    # Unknown query — return zeros
    else:
        pod_values = {pod: 0.0 for pod in FAKE_PODS}

    return JSONResponse(content=make_metric_response(pod_values))


# ─────────────────────────────────────────────
# START THE MOCK SERVER
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("Mock Prometheus Server Started")
    print("Listening on http://localhost:9090")
    print("This simulates a real Prometheus instance")
    print("Press Ctrl+C to stop.")
    print("=" * 50)
    
    # Run on port 9090 — same port as real Prometheus
    # This way collector.py needs zero changes to work
    uvicorn.run(app, host="0.0.0.0", port=9090)