# plan/rules.py
# This is the PLAN phase of MAPE-K.
#
# What this file does:
# 1. Receives anomaly alerts from the detector
# 2. Looks at what kind of anomaly it is
# 3. Decides the best healing action to take
# 4. Returns a structured healing plan
#
# Think of this as the doctor deciding the treatment
# after the nurse reports abnormal readings.
# The doctor has a rulebook — if X then do Y.

from datetime import datetime

# ─────────────────────────────────────────────
# HEALING ACTIONS
# These are the possible actions our system can take.
# Each is a string constant so we never make typos.
# ─────────────────────────────────────────────

ACTION_RESTART_POD = "restart_pod"
ACTION_SCALE_UP = "scale_up"
ACTION_RESTART_DEPLOYMENT = "restart_deployment"
ACTION_ESCALATE = "escalate_to_human"
ACTION_NONE = "no_action"

# ─────────────────────────────────────────────
# THRESHOLDS
# These numbers define what counts as "too high"
# for each metric type.
# ─────────────────────────────────────────────

CPU_CRITICAL_THRESHOLD = 0.85      # 85% CPU = critical
MEMORY_CRITICAL_THRESHOLD = 500_000_000  # 500MB in bytes   # 90% memory = critical
ERROR_RATE_THRESHOLD = 0.50        # 50% error rate = critical
MULTI_POD_THRESHOLD = 3            # 3+ pods failing = escalate

# ─────────────────────────────────────────────
# HEALING PLAN STRUCTURE
# Every decision we make is wrapped in this
# dictionary structure so the executor knows
# exactly what to do.
# ─────────────────────────────────────────────

def make_plan(action, pod, reason, priority="medium"):
    """
    Creates a structured healing plan.

    Parameters:
    - action: what to do (one of the ACTION_ constants above)
    - pod: which pod to act on
    - reason: why we made this decision (for logging)
    - priority: low / medium / high / critical

    Returns a dictionary the executor can act on directly.
    """
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "action": action,
        "target_pod": pod,
        "reason": reason,
        "priority": priority,
        "status": "pending"  # executor will update this to "done"
    }


# ─────────────────────────────────────────────
# THE RULE ENGINE
# This is the heart of the Plan phase.
# It takes anomaly results and metrics,
# and produces healing plans.
# ─────────────────────────────────────────────

def decide_healing_actions(anomaly_results, latest_metrics=None):
    """
    Main function — takes detector output and returns
    a list of healing plans.

    Parameters:
    - anomaly_results: list of dicts from detector.py
      Each dict has: pod, reconstruction_error, is_anomaly
    - latest_metrics: optional DataFrame with current metric values
      Used to make smarter decisions about what kind of anomaly it is

    Returns:
    - list of healing plan dicts
    """
    plans = []

    # Get list of anomalous pods
    anomalous_pods = [
        r for r in anomaly_results if r["is_anomaly"]
    ]

    # ── Rule 0: No anomalies → no action needed ──
    if not anomalous_pods:
        print("  [Planner] All pods healthy — no action needed.")
        return []

    # ── Rule 1: Too many pods failing → escalate ──
    # If 3 or more pods are failing at the same time,
    # this is likely a cluster-wide problem that needs
    # human attention — our rules can't fix everything.
    if len(anomalous_pods) >= MULTI_POD_THRESHOLD:
        print(f"  [Planner] {len(anomalous_pods)} pods failing — escalating!")
        plans.append(make_plan(
            action=ACTION_ESCALATE,
            pod="cluster",
            reason=f"{len(anomalous_pods)} pods simultaneously anomalous: "
                   f"{[p['pod'] for p in anomalous_pods]}",
            priority="critical"
        ))
        # We still try to heal individual pods below
        # so we don't just give up

    # ── Rules 2-4: Handle each anomalous pod ──
    for pod_result in anomalous_pods:
        pod = pod_result["pod"]
        error = pod_result["reconstruction_error"]

        # Try to get specific metric values for smarter decisions
        cpu = None
        memory = None
        http_errors = None

        if latest_metrics is not None and pod in latest_metrics["pod"].values:
            pod_row = latest_metrics[
                latest_metrics["pod"] == pod
            ].iloc[0]
            cpu = pod_row.get("cpu_usage", None)
            memory = pod_row.get("memory_usage", None)
            http_errors = pod_row.get("http_errors", None)

        # ── Rule 2: High CPU → scale up ──
        # If we know CPU is the problem, adding more replicas
        # distributes the load across more pods.
        if cpu is not None and cpu > CPU_CRITICAL_THRESHOLD:
            print(f"  [Planner] {pod}: HIGH CPU ({cpu:.2%}) → scale up")
            plans.append(make_plan(
                action=ACTION_SCALE_UP,
                pod=pod,
                reason=f"CPU usage at {cpu:.2%}, above {CPU_CRITICAL_THRESHOLD:.0%} threshold",
                priority="high"
            ))

        # ── Rule 3: High error rate → restart deployment ──
        # If the pod is returning lots of errors, something is
        # wrong with the application itself — restart the whole
        # deployment to get a clean state.
        elif http_errors is not None and http_errors > ERROR_RATE_THRESHOLD:
            print(f"  [Planner] {pod}: HIGH ERROR RATE ({http_errors:.2%}) → restart deployment")
            plans.append(make_plan(
                action=ACTION_RESTART_DEPLOYMENT,
                pod=pod,
                reason=f"HTTP error rate at {http_errors:.2%}, above {ERROR_RATE_THRESHOLD:.0%} threshold",
                priority="high"
            ))

        # ── Rule 4: High memory → restart pod ──
        # Memory leaks are fixed by restarting — the pod
        # starts fresh with clean memory.
        elif memory is not None and memory > MEMORY_CRITICAL_THRESHOLD:
            memory_mb = memory / 1_000_000
            threshold_mb = MEMORY_CRITICAL_THRESHOLD / 1_000_000
            print(f"  [Planner] {pod}: HIGH MEMORY ({memory_mb:.0f}MB) → restart pod")
            plans.append(make_plan(
                action=ACTION_RESTART_POD,
                pod=pod,
                reason=f"Memory usage at {memory_mb:.0f}MB, above {threshold_mb:.0f}MB threshold",
                priority="medium"
            ))

        # ── Rule 5: Unknown anomaly type → restart pod ──
        # We detected something is wrong but can't pinpoint
        # the exact metric. Restarting is the safest default
        # action — it fixes most transient issues.
        else:
            print(f"  [Planner] {pod}: ANOMALY (error={error:.4f}) → restart pod (default)")
            plans.append(make_plan(
                action=ACTION_RESTART_POD,
                pod=pod,
                reason=f"Anomaly detected (reconstruction error={error:.4f}), cause unclear",
                priority="medium"
            ))

    return plans


# ─────────────────────────────────────────────
# PRINT PLANS
# ─────────────────────────────────────────────

def print_plans(plans):
    """
    Prints the healing plans in a readable format.
    """
    if not plans:
        return

    print(f"\n  {'='*50}")
    print(f"  HEALING PLANS ({len(plans)} action(s) queued):")
    print(f"  {'='*50}")

    for i, plan in enumerate(plans, 1):
        print(f"  [{i}] Action   : {plan['action']}")
        print(f"      Target   : {plan['target_pod']}")
        print(f"      Reason   : {plan['reason']}")
        print(f"      Priority : {plan['priority']}")
        print(f"      Time     : {plan['timestamp']}")
        print()


# ─────────────────────────────────────────────
# STANDALONE TEST
# Run this file directly to test the rule engine
# with fake anomaly data — no detector needed.
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("MAPE-K Planner - Rule Engine Test")
    print("=" * 60)

    # Simulate detector output — 2 anomalous pods
    fake_anomaly_results = [
        {"pod": "frontend", "reconstruction_error": 0.45, "is_anomaly": True},
        {"pod": "cartservice", "reconstruction_error": 0.12, "is_anomaly": False},
        {"pod": "paymentservice", "reconstruction_error": 0.38, "is_anomaly": True},
        {"pod": "emailservice", "reconstruction_error": 0.08, "is_anomaly": False},
    ]

    print("\nTest 1: 2 anomalous pods (below escalation threshold)")
    print("-" * 60)
    plans = decide_healing_actions(fake_anomaly_results)
    print_plans(plans)

    # Simulate 3+ pods failing — should trigger escalation
    fake_many_failures = [
        {"pod": "frontend", "reconstruction_error": 0.45, "is_anomaly": True},
        {"pod": "cartservice", "reconstruction_error": 0.41, "is_anomaly": True},
        {"pod": "paymentservice", "reconstruction_error": 0.38, "is_anomaly": True},
        {"pod": "emailservice", "reconstruction_error": 0.35, "is_anomaly": True},
    ]

    print("\nTest 2: 4 anomalous pods (above escalation threshold)")
    print("-" * 60)
    plans = decide_healing_actions(fake_many_failures)
    print_plans(plans)

    # Simulate no anomalies
    fake_all_normal = [
        {"pod": "frontend", "reconstruction_error": 0.05, "is_anomaly": False},
        {"pod": "cartservice", "reconstruction_error": 0.03, "is_anomaly": False},
    ]

    print("\nTest 3: All pods normal")
    print("-" * 60)
    plans = decide_healing_actions(fake_all_normal)
    print_plans(plans)