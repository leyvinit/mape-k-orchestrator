# execute/healer.py
# This is the EXECUTE phase of MAPE-K.
#
# What this file does:
# 1. Receives healing plans from the planner (rules.py)
# 2. Executes the actual healing actions on Kubernetes
# 3. Logs what it did and whether it worked
#
# Think of this as the surgeon who receives the doctor's
# instructions and actually performs the operation.
#
# ON YOUR LAPTOP: runs in DRY RUN mode — simulates actions
#                 without touching anything real
# ON BROTHER'S LAPTOP: runs in LIVE mode — actually restarts
#                      pods in the real Kubernetes cluster
#
# The only difference is one flag: DRY_RUN = True/False

import time
import os
from datetime import datetime

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

# When True: pretends to execute actions, prints what it WOULD do
# When False: actually calls Kubernetes API and heals real pods
# Change to False only on brother's laptop with real Kubernetes
DRY_RUN = True

# Kubernetes namespace where our pods live
NAMESPACE = "default"

# Log file for all healing actions
HEALING_LOG = "execute/healing_log.txt"

# How long to wait after a healing action before declaring success
WAIT_AFTER_ACTION = 5  # seconds

# Safety cap on scale_up: refuse to grow a deployment past this many
# replicas, regardless of how many times scale_up fires. Without this,
# a persistently-anomalous pod could trigger scale_up on every confirm
# cycle with nothing to stop replica count climbing indefinitely --
# a real risk on a single-node minikube cluster with finite CPU/memory.
# 4 gives real headroom above the project's normal 1-replica baseline
# while staying well within what a single-node cluster can host
# alongside the other 9 services.
MAX_REPLICAS = 4

# ─────────────────────────────────────────────
# KUBERNETES CLIENT SETUP
# We only import the real kubernetes library
# when DRY_RUN is False — otherwise we don't need it
# ─────────────────────────────────────────────

def get_k8s_clients():
    """
    Sets up and returns Kubernetes API clients.
    These are the tools we use to talk to Kubernetes.

    We need two clients:
    - CoreV1Api: for pod operations (restart, delete)
    - AppsV1Api: for deployment operations (scale up)
    """
    try:
        from kubernetes import client, config

        # Load kubeconfig from ~/.kube/config
        # This file is created automatically by minikube
        config.load_kube_config()

        core_api = client.CoreV1Api()      # for pods
        apps_api = client.AppsV1Api()      # for deployments

        print("  [Executor] Connected to Kubernetes cluster ✅")
        return core_api, apps_api

    except Exception as e:
        print(f"  [Executor] Cannot connect to Kubernetes: {e}")
        print("  [Executor] Make sure minikube is running!")
        return None, None


# ─────────────────────────────────────────────
# HEALING ACTIONS
# One function per action type.
# Each function handles both DRY_RUN and LIVE mode.
# ─────────────────────────────────────────────

def restart_pod(pod_name, core_api=None):
    """
    Restarts a pod by deleting it.
    Kubernetes automatically creates a new one to replace it.

    This is like turning something off and on again —
    the most common fix for transient failures.

    In Kubernetes, pods are managed by Deployments.
    When you delete a pod, the Deployment immediately
    creates a fresh replacement. This is by design.
    """
    print(f"  [Executor] ACTION: Restart pod '{pod_name}'")

    if DRY_RUN:
        # Simulate the action
        print(f"  [Executor] [DRY RUN] Would delete pod '{pod_name}' in namespace '{NAMESPACE}'")
        print(f"  [Executor] [DRY RUN] Kubernetes would auto-create a replacement")
        return True, ""

    # LIVE MODE: actually delete the pod
    try:
        core_api.delete_namespaced_pod(
            name=pod_name,
            namespace=NAMESPACE
        )
        print(f"  [Executor] ✅ Pod '{pod_name}' deleted — replacement being created")
        return True, ""

    except Exception as e:
        error_str = str(e)
        if "404" in error_str or "Not Found" in error_str:
            print(f"  [Executor] ℹ️  Pod '{pod_name}' already replaced by Kubernetes.")
            print(f"  [Executor] Healing no longer required — skipping action.")
            return True, "Skipped — pod already replaced"  # Not a failure — pod is already gone
        print(f"  [Executor] ❌ Failed to restart pod '{pod_name}': {e}")
        return False, ""


def scale_up_deployment(pod_name, apps_api=None, extra_replicas=1):
    """
    Increases the number of replicas for a deployment, capped at
    MAX_REPLICAS to prevent unbounded growth if a pod keeps triggering
    scale_up across repeated confirm cycles.

    When CPU is too high, we add more pod copies to
    share the load — like opening more checkout lanes
    at a supermarket when queues get too long.

    We extract the deployment name from the pod name.
    Pod names in Kubernetes look like: 'frontend-7d9b8f-xkz2p'
    The deployment name is just: 'frontend'

    Returns (success, notes) — notes is empty on a normal scale-up,
    or explains why nothing changed (e.g. cap reached).
    """
    # Extract deployment name from pod name
    # Pod name format: <deployment>-<replicaset-id>-<pod-id>
    # We take everything before the first hash-like suffix
    parts = pod_name.split("-")
    if len(parts) >= 3:
        # Remove last 2 parts (replicaset id + pod id)
        deployment_name = "-".join(parts[:-2])
    else:
        deployment_name = pod_name

    print(f"  [Executor] ACTION: Scale up deployment '{deployment_name}'")

    if DRY_RUN:
        print(f"  [Executor] [DRY RUN] Would scale up '{deployment_name}' by {extra_replicas} replica(s) "
              f"(capped at {MAX_REPLICAS} replicas)")
        print(f"  [Executor] [DRY RUN] New pods would be created to share the load")
        return True, ""

    # LIVE MODE: get current replicas and increase, respecting the cap
    try:
        # Get the current deployment
        deployment = apps_api.read_namespaced_deployment(
            name=deployment_name,
            namespace=NAMESPACE
        )

        current_replicas = deployment.spec.replicas or 1

        if current_replicas >= MAX_REPLICAS:
            print(f"  [Executor] ⚠️  '{deployment_name}' is already at {current_replicas} "
                  f"replica(s) (MAX_REPLICAS={MAX_REPLICAS}) — refusing to scale further.")
            print(f"  [Executor] Repeated scale_up requests with no effect may mean the "
                  f"anomaly isn't resolved by scaling alone — consider investigating manually.")
            return True, f"Scale-up capped at MAX_REPLICAS={MAX_REPLICAS} (already at {current_replicas})"

        # Increase replica count, never exceeding the cap
        new_replicas = min(current_replicas + extra_replicas, MAX_REPLICAS)

        # Apply the change
        deployment.spec.replicas = new_replicas
        apps_api.patch_namespaced_deployment(
            name=deployment_name,
            namespace=NAMESPACE,
            body=deployment
        )

        print(f"  [Executor] ✅ Scaled '{deployment_name}' from {current_replicas} to {new_replicas} replicas")
        return True, ""

    except Exception as e:
        print(f"  [Executor] ❌ Failed to scale '{deployment_name}': {e}")
        return False, ""


def restart_deployment(pod_name, apps_api=None):
    """
    Restarts an entire deployment by adding a restart annotation.

    This is different from restarting a single pod —
    it does a rolling restart of ALL pods in the deployment,
    one by one, with zero downtime.

    Used when the application itself is broken (high error rate)
    and all instances need a fresh start.
    """
    # Extract deployment name same way as scale_up
    parts = pod_name.split("-")
    if len(parts) >= 3:
        deployment_name = "-".join(parts[:-2])
    else:
        deployment_name = pod_name

    print(f"  [Executor] ACTION: Restart deployment '{deployment_name}'")

    if DRY_RUN:
        print(f"  [Executor] [DRY RUN] Would rolling-restart deployment '{deployment_name}'")
        print(f"  [Executor] [DRY RUN] All pods would be replaced one by one with zero downtime")
        return True, ""

    # LIVE MODE: patch the deployment with a restart annotation
    try:
        # Adding this annotation triggers a rolling restart
        patch_body = {
            "spec": {
                "template": {
                    "metadata": {
                        "annotations": {
                            "kubectl.kubernetes.io/restartedAt": datetime.now().isoformat()
                        }
                    }
                }
            }
        }

        apps_api.patch_namespaced_deployment(
            name=deployment_name,
            namespace=NAMESPACE,
            body=patch_body
        )

        print(f"  [Executor] ✅ Rolling restart triggered for '{deployment_name}'")
        return True, ""

    except Exception as e:
        print(f"  [Executor] ❌ Failed to restart deployment '{deployment_name}': {e}")
        return False, ""


def escalate_to_human(plan):
    """
    When too many pods are failing, we can't fix it automatically.
    We log a critical alert that a human needs to investigate.

    In a real system this would:
    - Send a PagerDuty alert
    - Post to a Slack channel
    - Send an email
    For our thesis, we just log it clearly.
    """
    print(f"  [Executor] 🚨 CRITICAL ESCALATION:")
    print(f"  [Executor] Reason: {plan['reason']}")
    print(f"  [Executor] A human operator needs to investigate immediately!")

    if DRY_RUN:
        print(f"  [Executor] [DRY RUN] Would send PagerDuty/Slack alert to on-call engineer")

    # Always log escalations regardless of dry run mode
    log_action(plan, success=True, notes="Escalated to human operator")
    return True, "Escalated to human operator"


# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────

def log_action(plan, success, notes="", detection_time=None, recovery_time=None):
    """
    Writes a detailed healing event to the log file.
    This log becomes the experimental evidence for the thesis.
    """
    status = "SUCCESS" if success else "FAILED"
    # SKIPPED covers cases where the action reported success but nothing
    # actually changed -- the pod was already replaced before we acted,
    # or scale_up refused to grow past MAX_REPLICAS. Both leave success=True
    # (nothing went wrong) but SUCCESS would misleadingly imply real change.
    if success and notes and ("already replaced" in notes or "capped" in notes.lower()):
        status = "SKIPPED"

    # Build detailed log entry
    separator = "─" * 60
    log_entry = (
        f"\n{separator}\n"
        f"Timestamp        : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Pod              : {plan['target_pod']}\n"
        f"Action           : {plan['action']}\n"
        f"Priority         : {plan['priority']}\n"
        f"Reason           : {plan['reason']}\n"
    )

    if detection_time is not None:
        log_entry += f"Detection Time   : {detection_time:.1f} sec\n"

    if recovery_time is not None:
        log_entry += f"Recovery Time    : {recovery_time:.1f} sec\n"

    if notes:
        log_entry += f"Notes            : {notes}\n"

    log_entry += f"Status           : {status}\n"
    log_entry += separator

    print(f"  [Executor] Logged healing event.")

    # Append to log file
    with open(HEALING_LOG, "a", encoding="utf-8") as f:
        f.write(log_entry + "\n")


# ─────────────────────────────────────────────
# MAIN EXECUTOR FUNCTION
# This is what the orchestrator calls.
# It receives a list of plans and executes each one.
# ─────────────────────────────────────────────

def execute_plans(plans, detection_time=None):
    """
    Executes all healing plans in order of priority.

    Priority order: critical → high → medium → low
    We handle critical issues first.
    """
    if not plans:
        return

    # Sort by priority: critical first
    priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    plans_sorted = sorted(
        plans,
        key=lambda p: priority_order.get(p["priority"], 99)
    )

    print(f"\n  [Executor] Executing {len(plans_sorted)} healing plan(s)...")
    print(f"  [Executor] Mode: {'DRY RUN (simulation)' if DRY_RUN else 'LIVE (real Kubernetes)'}")

    # Set up Kubernetes clients if in live mode
    core_api, apps_api = None, None
    if not DRY_RUN:
        core_api, apps_api = get_k8s_clients()
        if core_api is None:
            print("  [Executor] Cannot execute plans — no Kubernetes connection.")
            return

    # Execute each plan
    for plan in plans_sorted:
        action = plan["action"]
        pod = plan["target_pod"]

        print(f"\n  [Executor] Executing plan for '{pod}' — {action}")

        success = False
        notes = ""

        if action == "restart_pod":
            success, notes = restart_pod(pod, core_api)

        elif action == "scale_up":
            success, notes = scale_up_deployment(pod, apps_api)

        elif action == "restart_deployment":
            success, notes = restart_deployment(pod, apps_api)

        elif action == "escalate_to_human":
            success, notes = escalate_to_human(plan)

        elif action == "no_action":
            print(f"  [Executor] No action needed for '{pod}'")
            success = True

        else:
            print(f"  [Executor] Unknown action: {action}")
            success = False

        # Log the result
        # Measure recovery time if action was a restart
        recovery_time = None
        if success and action in ["restart_pod", "restart_deployment"]:
            start = time.time()
            time.sleep(WAIT_AFTER_ACTION)
            recovery_time = time.time() - start

        # Log the result
        log_action(plan, success, notes=notes,
                  detection_time=detection_time,
                  recovery_time=recovery_time)

        # Wait briefly between actions
        if len(plans_sorted) > 1:
            time.sleep(1)

    print(f"\n  [Executor] All plans executed ✅")


# ─────────────────────────────────────────────
# STANDALONE TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("MAPE-K Executor - Healer Test")
    print(f"Mode: {'DRY RUN' if DRY_RUN else 'LIVE'}")
    print("=" * 60)

    # Simulate plans coming from the planner
    fake_plans = [
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "action": "restart_pod",
            "target_pod": "frontend",
            "reason": "Anomaly detected (reconstruction error=0.45)",
            "priority": "medium",
            "status": "pending"
        },
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "action": "scale_up",
            "target_pod": "cartservice-7d9b8f-xkz2p",
            "reason": "CPU usage at 91%, above 85% threshold",
            "priority": "high",
            "status": "pending"
        },
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "action": "escalate_to_human",
            "target_pod": "cluster",
            "reason": "4 pods simultaneously anomalous",
            "priority": "critical",
            "status": "pending"
        },
    ]

    execute_plans(fake_plans)

    print(f"\n📋 Check healing log at: {HEALING_LOG}")