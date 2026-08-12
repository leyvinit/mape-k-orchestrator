# fault_injection/kill_pod.py
# This script simulates failures by deliberately killing pods.
# Used to test and validate our self-healing system.
# This is what we use instead of Chaos Mesh.

from kubernetes import client, config
import time
import sys
from datetime import datetime

# Load kubeconfig
config.load_kube_config()
core_api = client.CoreV1Api()

NAMESPACE = "default"

def list_pods():
    """Lists all running pods in the default namespace."""
    pods = core_api.list_namespaced_pod(namespace=NAMESPACE)
    print("\nRunning pods:")
    print("-" * 50)
    for i, pod in enumerate(pods.items):
        print(f"  [{i}] {pod.metadata.name} — {pod.status.phase}")
    print("-" * 50)
    return [pod.metadata.name for pod in pods.items]

def kill_pod(pod_name):
    """Deletes a pod to simulate a failure."""
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 💥 Killing pod: {pod_name}")
    try:
        core_api.delete_namespaced_pod(
            name=pod_name,
            namespace=NAMESPACE
        )
        print(f"✅ Pod '{pod_name}' killed successfully!")
        print(f"   Kubernetes will create a replacement automatically.")
        print(f"   Watch your orchestrator detect and respond to this!")
    except Exception as e:
        print(f"❌ Failed to kill pod: {e}")

if __name__ == "__main__":
    print("=" * 50)
    print("MAPE-K Fault Injection Tool")
    print("=" * 50)

    # List available pods
    pod_names = list_pods()

    # Ask which pod to kill
    print("\nEnter the number of the pod to kill: ", end="")
    try:
        choice = int(input())
        if 0 <= choice < len(pod_names):
            kill_pod(pod_names[choice])
        else:
            print("Invalid choice!")
    except ValueError:
        print("Please enter a number!")