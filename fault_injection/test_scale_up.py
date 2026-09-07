# fault_injection/test_scale_up.py
#
# TARGETED EXECUTOR VALIDATION — not an end-to-end detection test.
#
# WHY THIS EXISTS: rules.py's CPU rule checks a pod's raw cpu_usage
# against a FIXED absolute threshold (CPU_CRITICAL_THRESHOLD = 0.85,
# i.e. 85% of one full core). But every pod in this cluster has a real
# Kubernetes CPU limit of 125m-300m (0.125-0.3 cores) — Kubernetes'
# own CFS throttling makes it structurally impossible for any pod to
# ever really use 0.85 cores, no matter how hard it's stressed. This
# is the same absolute-vs-per-pod-limit mismatch we found and fixed in
# the predictive detector (see detector_lstm.py's DANGER_PERCENT_OF_LIMIT)
# — except rules.py was deliberately left untouched all project, so it
# still has the old bug. That means scale_up can basically never fire
# ORGANICALLY via real stress injection in this cluster as currently
# configured.
#
# Rather than leave scale_up_deployment() and the MAX_REPLICAS cap
# completely unvalidated against a real cluster, this script constructs
# a plan directly (bypassing detection) and feeds it straight to
# execute_plans() — the exact same function orchestrator.py,
# orchestrator_predictive.py, and orchestrator_hybrid.py all call. This
# proves the EXECUTOR path works correctly against real Kubernetes,
# including the cap, even though it doesn't prove organic detection
# would ever reach this action given rules.py's current threshold.
#
# This distinction should be stated explicitly wherever this test's
# results are reported — it is a component-level validation, not a
# demonstration that the full detect-to-execute pipeline would trigger
# scale_up on its own.

import sys
import time
from datetime import datetime
from kubernetes import client, config

sys.path.insert(0, ".")
from execute.healer import execute_plans, DRY_RUN, MAX_REPLICAS, NAMESPACE

config.load_kube_config()
core_api = client.CoreV1Api()
apps_api = client.AppsV1Api()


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


def deployment_name_from_pod(pod_name):
    parts = pod_name.split("-")
    if len(parts) >= 3:
        return "-".join(parts[:-2])
    return pod_name


def get_current_replicas(deployment_name):
    try:
        deployment = apps_api.read_namespaced_deployment(name=deployment_name, namespace=NAMESPACE)
        return deployment.spec.replicas or 1
    except Exception as e:
        print(f"  ⚠️  Could not read current replica count: {e}")
        return None


def make_test_plan(pod_name):
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "action": "scale_up",
        "target_pod": pod_name,
        "reason": "[TEST] Manually triggered scale_up validation — see test_scale_up.py docstring "
                  "for why organic triggering is not currently reachable via rules.py's fixed "
                  "0.85 CPU threshold against real per-pod limits of 125m-300m.",
        "priority": "high",
        "status": "pending",
    }


def scale_back_down(deployment_name):
    """Cleanup: reset the deployment back to 1 replica after testing,
    so the test doesn't leave extra pods permanently consuming
    cluster resources."""
    try:
        deployment = apps_api.read_namespaced_deployment(name=deployment_name, namespace=NAMESPACE)
        deployment.spec.replicas = 1
        apps_api.patch_namespaced_deployment(name=deployment_name, namespace=NAMESPACE, body=deployment)
        print(f"  ✅ Scaled '{deployment_name}' back down to 1 replica (cleanup)")
    except Exception as e:
        print(f"  ⚠️  Cleanup scale-down failed: {e}")


if __name__ == "__main__":
    print("=" * 65)
    print("MAPE-K Executor Validation — scale_up + MAX_REPLICAS cap test")
    print("=" * 65)

    if DRY_RUN:
        print("\n❌ This test requires LIVE mode to actually validate the real")
        print("   Kubernetes API calls and the MAX_REPLICAS cap. Your current")
        print("   execute/healer.py has DRY_RUN = True.")
        print("\n   Set DRY_RUN = False in execute/healer.py, then rerun this script.")
        sys.exit(1)

    print(f"\nMAX_REPLICAS is set to {MAX_REPLICAS}.")
    print("This test will call execute_plans() with a real scale_up plan")
    print(f"repeatedly (up to {MAX_REPLICAS + 2} times) against your chosen pod's")
    print("deployment, to observe:")
    print(f"  1. Normal scaling: 1 → 2 → 3 → ... up to {MAX_REPLICAS}")
    print(f"  2. The cap correctly refusing to exceed {MAX_REPLICAS} replicas")
    print("\nThis is a targeted EXECUTOR test (see script docstring) — it does")
    print("NOT go through detection or planning, only the real Execute phase.")

    pods = list_pods()
    print("\nEnter the number of the pod whose DEPLOYMENT you want to test: ", end="")
    pod_choice = int(input().strip())
    pod_name = pods[pod_choice]
    deployment_name = deployment_name_from_pod(pod_name)

    starting_replicas = get_current_replicas(deployment_name)
    print(f"\nTarget deployment: '{deployment_name}' (currently {starting_replicas} replica(s))")

    confirm = input("\nProceed with the live scale_up test? (yes/no): ").strip().lower()
    if confirm != "yes":
        print("Cancelled.")
        sys.exit(0)

    attempts = MAX_REPLICAS + 2  # a couple extra attempts past the cap, to confirm it holds
    for i in range(1, attempts + 1):
        print(f"\n{'=' * 50}")
        print(f"ATTEMPT {i}/{attempts}")
        print(f"{'=' * 50}")

        plan = make_test_plan(pod_name)
        execute_plans([plan])

        time.sleep(2)  # let the API settle before reading it back
        current = get_current_replicas(deployment_name)
        print(f"\n  → Deployment '{deployment_name}' now at {current} replica(s) "
              f"(cap = {MAX_REPLICAS})")

        if current is not None and current >= MAX_REPLICAS and i > MAX_REPLICAS - starting_replicas:
            print(f"  ✅ Cap confirmed holding at {MAX_REPLICAS} across repeated attempts.")

    print(f"\n{'=' * 65}")
    print("TEST COMPLETE")
    print(f"{'=' * 65}")
    final_replicas = get_current_replicas(deployment_name)
    print(f"Final replica count: {final_replicas} (expected: {MAX_REPLICAS})")

    cleanup = input(f"\nScale '{deployment_name}' back down to 1 replica now? (yes/no): ").strip().lower()
    if cleanup == "yes":
        scale_back_down(deployment_name)
    else:
        print(f"  ℹ️  Leaving '{deployment_name}' at {final_replicas} replicas. "
              f"Remember to scale it down manually later:")
        print(f"     kubectl scale deployment {deployment_name} -n {NAMESPACE} --replicas=1")

    print(f"\n📋 Check healing log at: execute/healing_log.txt")
    print(f"   Look for {attempts} entries — the first several should show Status: SUCCESS,")
    print(f"   the later ones (once capped) should show Status: SKIPPED.")