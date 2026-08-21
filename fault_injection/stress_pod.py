# fault_injection/stress_pod.py
# Injects gradual CPU or memory stress into a running pod.
# Uses kubectl exec to run a stress command inside the pod.
# This simulates realistic gradual degradation scenarios.
#
# FIX: kubectl exec can transiently fail with
#   "unable to upgrade connection: container not found"
# if the target container recently restarted (e.g. from a previous
# stress/kill run, or OOM). This is almost always momentary, so we
# retry a couple of times with a short delay before giving up.

import subprocess
import time
import sys
from datetime import datetime
from kubernetes import client, config

config.load_kube_config()
core_api = client.CoreV1Api()
NAMESPACE = "default"

# Retry settings for transient "container not found" errors
EXEC_RETRIES = 3
EXEC_RETRY_DELAY_SECONDS = 3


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


def run_kubectl_exec_with_retry(cmd, pod_name):
    """
    Runs a kubectl exec command, retrying on the transient
    "container not found" / "unable to upgrade connection" error
    that happens when the target container recently restarted.

    Returns the final subprocess.CompletedProcess (success or failure)
    after retries are exhausted, or None if a non-retryable exception
    occurred.
    """
    last_result = None

    for attempt in range(1, EXEC_RETRIES + 1):
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            last_result = result

            if result.returncode == 0:
                return result

            # Only retry on the specific transient connection error —
            # other failures (e.g. missing python3) should fail fast.
            transient = (
                "unable to upgrade connection" in result.stderr
                or "container not found" in result.stderr
            )

            if transient and attempt < EXEC_RETRIES:
                print(f"  ⏳ Container not ready yet (attempt {attempt}/{EXEC_RETRIES}), "
                      f"retrying in {EXEC_RETRY_DELAY_SECONDS}s...")
                time.sleep(EXEC_RETRY_DELAY_SECONDS)
                continue
            else:
                return result

        except subprocess.TimeoutExpired:
            print(f"  ⚠️  Command timed out on attempt {attempt}/{EXEC_RETRIES}")
            if attempt < EXEC_RETRIES:
                time.sleep(EXEC_RETRY_DELAY_SECONDS)
                continue
            return None
        except Exception as e:
            print(f"  ❌ Error: {e}")
            return None

    return last_result


def stress_cpu(pod_name, duration_seconds=120, cores=1, target_cpu_fraction=0.5):
    """
    Runs CPU stress inside a pod for a specified duration.
    Uses a simple Python busy-loop via kubectl exec.
    Works on any pod that has Python or sh available.

    IMPORTANT: an unthrottled "while true; do :; done" busy loop tries
    to consume a full CPU core. Many Online Boutique pods have tight
    CPU limits (e.g. emailservice is capped at 200m = 0.2 core). Pinning
    a full core against a 0.2-core limit causes heavy CFS throttling,
    which makes the app too slow to answer its liveness/readiness probes
    in time -> kubelet kills the container -> crash loop, instead of the
    gradual degradation we actually want to simulate.

    target_cpu_fraction throttles the loop by sleeping briefly between
    bursts of work, so it uses roughly that fraction of ONE core instead
    of maxing it out. Default 0.5 (about half a core) is safer for
    tightly-limited pods; raise it only for pods you've confirmed have
    a higher CPU limit (check with:
      kubectl get pod <name> -o jsonpath="{.spec.containers[0].resources.limits.cpu}")
    """
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Starting CPU stress on {pod_name}")
    print(f"  Duration: {duration_seconds} seconds")
    print(f"  Target CPU fraction: ~{target_cpu_fraction * 100:.0f}% of one core")
    print(f"  This simulates gradual CPU pressure...")

    # Busy-work in short bursts, then sleep briefly, so average CPU usage
    # stays near target_cpu_fraction instead of pinning 100% of a core.
    # burst_ms / (burst_ms + sleep_ms) ≈ target_cpu_fraction
    burst_ms = 50
    sleep_ms = int(burst_ms * (1 - target_cpu_fraction) / target_cpu_fraction)

    python_throttled_stress = (
        f"python3 -c \""
        f"import time; "
        f"end = time.time() + {duration_seconds}; "
        f"burst = {burst_ms} / 1000; "
        f"rest = {sleep_ms} / 1000; "
        f"exec('while time.time() < end:\\n"
        f" t0 = time.time()\\n"
        f" while time.time() - t0 < burst: pass\\n"
        f" time.sleep(rest)')"
        f"\" &"
    )

    cmd = [
        "kubectl", "exec", pod_name, "-n", NAMESPACE, "--",
        "sh", "-c", python_throttled_stress
    ]

    result = run_kubectl_exec_with_retry(cmd, pod_name)

    if result is not None and result.returncode == 0:
        print(f"  ✅ CPU stress started (python3) — will run for {duration_seconds} seconds")
        print(f"  Watch your collector.py terminal for CPU spike on {pod_name}")
        return

    # python3 not available (exit 127 = command not found) on minimal/
    # distroless-style images (common for Go services like checkoutservice,
    # productcatalogservice, shippingservice). Fall back to a pure POSIX
    # sh duty-cycle loop — only needs sh/date/sleep, which are present on
    # virtually any Linux container, even busybox-based ones.
    #
    # 1-second-granularity duty cycle: busy-loop for BURST_SEC seconds,
    # then sleep SLEEP_SEC seconds, repeat until duration elapses.
    # burst/(burst+sleep) ≈ target_cpu_fraction (coarser than the python
    # version since `date +%s` only has 1s resolution, but no Python needed).
    burst_sec = 1
    sleep_sec = max(1, round(burst_sec * (1 - target_cpu_fraction) / target_cpu_fraction))

    shell_throttled_stress = (
        f"end=$(( $(date +%s) + {duration_seconds} )); "
        f"while [ $(date +%s) -lt $end ]; do "
        f"t0=$(date +%s); "
        f"while [ $(( $(date +%s) - t0 )) -lt {burst_sec} ]; do :; done; "
        f"sleep {sleep_sec}; "
        f"done &"
    )

    fallback_cmd = [
        "kubectl", "exec", pod_name, "-n", NAMESPACE, "--",
        "sh", "-c", shell_throttled_stress
    ]

    print(f"  ⚠️  python3 not available on this pod (exit {result.returncode if result else '?'}) "
          f"— falling back to a pure-shell throttle...")

    fallback_result = run_kubectl_exec_with_retry(fallback_cmd, pod_name)

    if fallback_result is None:
        print(f"  ❌ CPU stress failed after retries — check pod status manually:")
        print(f"     kubectl describe pod {pod_name} -n {NAMESPACE}")
    elif fallback_result.returncode == 0:
        print(f"  ✅ CPU stress started (shell fallback) — will run for {duration_seconds} seconds")
        print(f"  Watch your collector.py terminal for CPU spike on {pod_name}")
    else:
        print(f"  ⚠️  kubectl exec failed after {EXEC_RETRIES} attempts: {fallback_result.stderr}")
        print(f"  This pod may not even have sh available — try kill_pod.py instead")


def stress_memory(pod_name, mb=200, duration_seconds=120):
    """
    Allocates memory inside a pod gradually to simulate a memory leak.
    Uses Python to allocate a large string inside the pod.
    """
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Starting memory stress on {pod_name}")
    print(f"  Allocating ~{mb}MB for {duration_seconds} seconds")
    print(f"  This simulates a gradual memory leak...")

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

    result = run_kubectl_exec_with_retry(cmd, pod_name)

    if result is None:
        print(f"  ❌ Memory stress failed after retries — check pod status manually:")
        print(f"     kubectl describe pod {pod_name} -n {NAMESPACE}")
    elif result.returncode == 0:
        print(f"  ✅ Memory stress started — holding {mb}MB for {duration_seconds} seconds")
        print(f"  Watch your collector.py terminal for memory spike on {pod_name}")
    else:
        print(f"  ⚠️  kubectl exec failed after {EXEC_RETRIES} attempts: {result.stderr}")
        print(f"  This pod may not have Python — trying sh fallback...")
        stress_cpu(pod_name, duration_seconds)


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