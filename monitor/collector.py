# monitor/collector.py
# This is the MONITOR phase of MAPE-K.
# It connects to Prometheus and collects metrics every 10 seconds.
# For now it works with a MOCK Prometheus so we can test on your laptop.
# When we move to brother's laptop, we just change one line (PROMETHEUS_URL).

import requests
import pandas as pd
import time
import os
from datetime import datetime

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

# This is the only line you change when moving to real Kubernetes.
# On your laptop: points to our mock server (we'll build that next)
# On brother's laptop: points to real Prometheus
PROMETHEUS_URL = "http://localhost:9090"

# How often we collect metrics (in seconds)
SCRAPE_INTERVAL = 10

# Where we save the collected data
OUTPUT_FILE = "monitor/metrics_log.csv"

# ─────────────────────────────────────────────
# METRICS WE COLLECT
# Each entry is: (metric_name, prometheus_query)
# ─────────────────────────────────────────────

QUERIES = {
    "cpu_usage": 'rate(container_cpu_usage_seconds_total{namespace="default"}[1m])',
    "memory_usage": 'container_memory_usage_bytes{namespace="default"}',
    "http_requests": 'rate(http_requests_total{namespace="default"}[1m])',
    "http_errors": 'rate(http_requests_total{namespace="default", status=~"5.."}[1m])',
}

# ─────────────────────────────────────────────
# FUNCTIONS
# ─────────────────────────────────────────────

def query_prometheus(metric_name, promql_query):
    """
    Sends one query to Prometheus and returns the results.
    
    Prometheus has an HTTP API at /api/v1/query
    We send our PromQL query as a URL parameter
    It returns JSON with the metric values
    """
    try:
        # Build the full URL for the Prometheus API
        url = f"{PROMETHEUS_URL}/api/v1/query"
        
        # Send the query as a parameter
        response = requests.get(url, params={"query": promql_query}, timeout=5)
        
        # Check if request was successful
        response.raise_for_status()
        
        # Parse the JSON response
        data = response.json()
        
        # Prometheus returns results in data.result
        results = data.get("data", {}).get("result", [])
        
        return results
    
    except requests.exceptions.ConnectionError:
        # This happens when Prometheus is not running
        print(f"  [WARNING] Cannot connect to Prometheus at {PROMETHEUS_URL}")
        return []
    
    except Exception as e:
        print(f"  [ERROR] Failed to query {metric_name}: {e}")
        return []


def parse_results(metric_name, results):
    """
    Converts raw Prometheus JSON into a clean list of rows.
    
    Prometheus returns data like this:
    [
        {
            "metric": {"pod": "frontend-abc123", "namespace": "default"},
            "value": [1234567890, "0.05"]   <- [timestamp, value]
        },
        ...
    ]
    We convert each result into a flat dictionary row.
    """
    rows = []
    
    for result in results:
        # Get the pod name from the metric labels
        pod_name = result.get("metric", {}).get("pod", "unknown")
        namespace = result.get("metric", {}).get("namespace", "default")
        
        # Get the value (index 1 is the actual value, index 0 is timestamp)
        value = float(result.get("value", [0, 0])[1])
        
        rows.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "pod": pod_name,
            "namespace": namespace,
            "metric": metric_name,
            "value": value
        })
    
    return rows


def collect_all_metrics():
    """
    Runs all queries and returns a combined list of metric rows.
    This is called once every SCRAPE_INTERVAL seconds.
    """
    all_rows = []
    
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Collecting metrics...")
    
    for metric_name, query in QUERIES.items():
        results = query_prometheus(metric_name, query)
        rows = parse_results(metric_name, results)
        all_rows.extend(rows)
        print(f"  {metric_name}: {len(rows)} pods found")
    
    return all_rows


def save_to_csv(rows):
    """
    Appends the collected rows to our CSV log file.
    If the file doesn't exist yet, it creates it with headers.
    """
    if not rows:
        print("  [INFO] No data to save this cycle.")
        return
    
    df = pd.DataFrame(rows)
    
    # If file exists, append without writing headers again
    file_exists = os.path.exists(OUTPUT_FILE)
    df.to_csv(OUTPUT_FILE, mode='a', header=not file_exists, index=False)
    
    print(f"  Saved {len(rows)} rows to {OUTPUT_FILE}")


def run_collector():
    """
    Main loop — runs forever, collecting metrics every SCRAPE_INTERVAL seconds.
    Press Ctrl+C to stop.
    """
    print("=" * 50)
    print("MAPE-K Monitor - Metric Collector Started")
    print(f"Prometheus URL: {PROMETHEUS_URL}")
    print(f"Scrape interval: {SCRAPE_INTERVAL} seconds")
    print(f"Output file: {OUTPUT_FILE}")
    print("Press Ctrl+C to stop.")
    print("=" * 50)
    
    while True:
        try:
            # Collect metrics
            rows = collect_all_metrics()
            
            # Save to CSV
            save_to_csv(rows)
            
            # Wait before next collection
            print(f"  Next collection in {SCRAPE_INTERVAL} seconds...")
            time.sleep(SCRAPE_INTERVAL)
        
        except KeyboardInterrupt:
            print("\n[INFO] Collector stopped by user.")
            break


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    run_collector()