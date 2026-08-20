# fault_injection/stress_pod.py
# Injects gradual CPU or memory stress into a running pod.
# Uses kubectl exec to run a stress command inside the pod.
# This simulates realistic gradual degradation scenarios.

import subprocess
import time
import sys
from datetime import datetime
from kubernetes import client, config

config.load_kube_config()
core_api = client.CoreV1Api()
NAMESPACE = "default"

def list_pods():
    pods = core_api.list_namespaced_pod(namespace=NAMESPACE)
    print("\nRunning pods:")
    print("-" * 50)
    running = []
    for i, pod in enumerate(pods.items):
        if pod.status.phase == "Running":
            print(f"  [{i}] {pod.metadata.name}")
            running.append(pod.metadata.name)
    print("-" * 50)
    return running

def stress_cpu(pod_name, duration_seconds=120, cores=1):
    """
    Runs CPU stress inside a pod for a specified duration.
    Uses a simple Python busy-loop via kubectl exec.
    Works on any pod that has Python or sh available.
    """
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Starting CPU stress on {pod_name}")
    print(f"  Duration: {duration_seconds} seconds")
    print(f"  This simulates gradual CPU pressure...")

    cmd = [
        "kubectl", "exec", pod_name, "-n", NAMESPACE, "--",
        "sh", "-c",
        f"timeout {duration_seconds} sh -c 'while true; do :; done' &"
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print(f"  ✅ CPU stress started — will run for {duration_seconds} seconds")
            print(f"  Watch your collector.py terminal for CPU spike on {pod_name}")
        else:
            print(f"  ⚠️  kubectl exec failed: {result.stderr}")
            print(f"  This pod may not support sh — try kill_pod.py instead")
    except subprocess.TimeoutExpired:
        print(f"  ⚠️  Command timed out — pod may not have sh available")
    except Exception as e:
        print(f"  ❌ Error: {e}")

def stress_memory(pod_name, mb=200, duration_seconds=120):
    """
    Allocates memory inside a pod gradually to simulate a memory leak.
    Uses Python to allocate a large string inside the pod.
    """
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Starting memory stress on {pod_name}")
    print(f"  Allocating ~{mb}MB for {duration_seconds} seconds")
    print(f"  This simulates a gradual memory leak...")

    # Python one-liner that allocates memory and holds it
    python_cmd = (
        f"python3 -c \""
        f"import time; "
        f"data = ' ' * {mb * 1024 * 1024}; "
        f"print('Memory allocated: {mb}MB'); "
        f"time.sleep({duration_seconds})"
        f"\" &"
    )

    cmd = [
        "kubectl", "exec", pod_name, "-n", NAMESPACE, "--",
        "sh", "-c", python_cmd
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print(f"  ✅ Memory stress started — holding {mb}MB for {duration_seconds} seconds")
            print(f"  Watch your collector.py terminal for memory spike on {pod_name}")
        else:
            print(f"  ⚠️  kubectl exec failed: {result.stderr}")
            print(f"  This pod may not have Python — trying sh fallback...")
            stress_cpu(pod_name, duration_seconds)
    except subprocess.TimeoutExpired:
        print(f"  ⚠️  Command timed out")
    except Exception as e:
        print(f"  ❌ Error: {e}")

if __name__ == "__main__":
    print("=" * 55)
    print("MAPE-K Fault Injection — Gradual Stress Tool")
    print("=" * 55)

    pods = list_pods()

    print("\nChoose stress type:")
    print("  [1] CPU stress (busy loop)")
    print("  [2] Memory stress (allocate RAM)")
    print("  [3] Kill pod (sudden crash — same as kill_pod.py)")

    stress_type = input("\nEnter choice (1/2/3): ").strip()

    print("\nEnter pod number: ", end="")
    pod_choice = int(input().strip())
    pod_name = pods[pod_choice]

    if stress_type == "1":
        print("\nDuration in seconds (recommended 120): ", end="")
        duration = int(input().strip() or "120")
        stress_cpu(pod_name, duration_seconds=duration)

    elif stress_type == "2":
        print("\nMemory in MB (recommended 200): ", end="")
        mb = int(input().strip() or "200")
        print("Duration in seconds (recommended 120): ", end="")
        duration = int(input().strip() or "120")
        stress_memory(pod_name, mb=mb, duration_seconds=duration)

    elif stress_type == "3":
        core_api.delete_namespaced_pod(name=pod_name, namespace=NAMESPACE)
        print(f"  ✅ Pod '{pod_name}' killed — Kubernetes creating replacement")

    else:
        print("Invalid choice.")