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
    Runs a kubectl exec command SYNCHRONOUSLY (blocks until it finishes
    or times out). Still used for short, quick commands like the
    connectivity check in run_kubectl_exec_background() below — NOT
    used anymore for the actual stress commands themselves, since
    those need to run in the background without blocking the script
    (see run_kubectl_exec_background()).

    Retries on the transient "container not found" / "unable to
    upgrade connection" error that happens when the target container
    recently restarted.
    """
    last_result = None

    for attempt in range(1, EXEC_RETRIES + 1):
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            last_result = result

            if result.returncode == 0:
                return result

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


def run_kubectl_exec_background(cmd, pod_name):
    """
    Launches a kubectl exec command that runs IN THE FOREGROUND inside
    the pod (no "&", no nohup needed inside the container at all), but
    launches the kubectl PROCESS ITSELF non-blockingly on the HOST side
    via subprocess.Popen instead of subprocess.run.

    Why this instead of backgrounding inside the container: some
    container runtimes kill everything spawned within a kubectl exec
    session when that session's connection closes, tracking the whole
    process tree directly rather than relying on signals like SIGHUP —
    meaning "nohup ... &" isn't always enough to survive it. This
    approach sidesteps that entirely: the exec connection simply STAYS
    OPEN for the full stress duration (kubectl keeps holding it),
    so nothing inside the pod ever needs to survive a disconnect.

    The kubectl subprocess keeps running on the host even after this
    Python script exits (verified: an unwaited Popen child is not
    killed when its parent exits, on Windows or Unix), so control
    returns to the user immediately, same as before.

    Since we don't wait for the full command, we can't get its final
    exit code the way run_kubectl_exec_with_retry() can. Instead, we
    poll briefly after a short delay to catch FAST failures (bad pod
    name, exec rejected, etc.) while still returning quickly for
    genuinely long-running commands.

    Returns:
    - (True, None) if the process is still running after the brief
      check — assumed successfully launched and in progress
    - (False, stderr_text) if it already exited — something failed
      immediately
    """
    for attempt in range(1, EXEC_RETRIES + 1):
        proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
        )

        time.sleep(2)  # give it a moment to fail fast if it's going to

        if proc.poll() is None:
            # Still running after 2s — treat as successfully launched.
            # It will keep running in the background on its own.
            return True, None

        # Already exited — something went wrong immediately.
        stderr_output = proc.stderr.read() if proc.stderr else ""
        transient = (
            "unable to upgrade connection" in stderr_output
            or "container not found" in stderr_output
        )

        if transient and attempt < EXEC_RETRIES:
            print(f"  ⏳ Container not ready yet (attempt {attempt}/{EXEC_RETRIES}), "
                  f"retrying in {EXEC_RETRY_DELAY_SECONDS}s...")
            time.sleep(EXEC_RETRY_DELAY_SECONDS)
            continue
        else:
            return False, stderr_output

    return False, stderr_output


def stress_cpu(pod_name, duration_seconds=120, cores=1, target_cpu_fraction=0.5):
    """
    Runs CPU stress inside a pod for a specified duration, using a
    pure POSIX sh duty-cycle loop — NO PYTHON REQUIRED, since we've
    confirmed no pod in this cluster has python3 installed (checked
    directly; see stress_memory()'s docstring for details).

    IMPORTANT: an unthrottled "while true; do :; done" busy loop tries
    to consume a full CPU core. Many Online Boutique pods have tight
    CPU limits (e.g. adservice is capped at 300m = 0.3 core). Pinning
    a full core against a fraction-of-a-core limit causes heavy CFS
    throttling, which makes the app too slow to answer its liveness/
    readiness probes in time -> kubelet kills the container -> crash
    loop, instead of the gradual degradation we actually want.

    target_cpu_fraction throttles the loop by sleeping briefly between
    bursts of work, so it uses roughly that fraction of ONE core
    instead of maxing it out. 1-second-granularity duty cycle (busy
    for BURST_SEC, sleep SLEEP_SEC, repeat) — coarser than a
    Python-timed loop would be, but needs nothing beyond sh/date/sleep,
    which are present on virtually any Linux container, even
    busybox-based ones.

    Runs IN THE FOREGROUND inside the pod (no "&", no nohup) — the
    kubectl exec CONNECTION itself is what's launched non-blockingly
    on the host side, via Popen. See run_kubectl_exec_background()
    for why this is more reliable than trying to detach a background
    process inside the container.
    """
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Starting CPU stress on {pod_name}")
    print(f"  Duration: {duration_seconds} seconds")
    print(f"  Target CPU fraction: ~{target_cpu_fraction * 100:.0f}% of one core")
    print(f"  This simulates gradual CPU pressure...")

    burst_sec = 1
    sleep_sec = max(1, round(burst_sec * (1 - target_cpu_fraction) / target_cpu_fraction))

    shell_throttled_stress = (
        f"end=$(( $(date +%s) + {duration_seconds} )); "
        f"while [ $(date +%s) -lt $end ]; do "
        f"t0=$(date +%s); "
        f"while [ $(( $(date +%s) - t0 )) -lt {burst_sec} ]; do :; done; "
        f"sleep {sleep_sec}; "
        f"done"
    )

    cmd = [
        "kubectl", "exec", pod_name, "-n", NAMESPACE, "--",
        "sh", "-c", shell_throttled_stress
    ]

    success, error_msg = run_kubectl_exec_background(cmd, pod_name)

    if success:
        print(f"  ✅ CPU stress started — will run for {duration_seconds} seconds")
        print(f"  Watch your collector.py terminal for CPU spike on {pod_name}")
    else:
        print(f"  ❌ CPU stress failed: {error_msg}")
        print(f"  This pod may not even have sh available — try kill_pod.py instead")


def stress_memory(pod_name, mb=200, duration_seconds=120):
    """
    Allocates memory inside a pod gradually to simulate a memory leak.

    Uses a pure POSIX sh technique — NO PYTHON REQUIRED — since we've
    confirmed no pod in this cluster has python3 installed (checked
    adservice, currencyservice, paymentservice, redis-cart directly;
    all reported "python3: not found"). Every earlier "successful"
    python3-based memory stress report was actually a false positive:
    backgrounding a command with "&" makes the wrapping shell return
    exit code 0 immediately, before ever checking whether the
    backgrounded command inside actually ran successfully — so
    kubectl exec appeared to succeed even when python3 didn't exist.

    The technique: read N bytes from /dev/zero, translate the null
    bytes to a printable character (shell variables can't hold nulls),
    and store the result in a shell variable. This forces the shell
    process to hold that many bytes of REAL, dirty (non-shared)
    memory for as long as the variable exists — verified locally via
    /proc/<pid>/status VmRSS before relying on it here, not just
    assumed to work.

    Runs IN THE FOREGROUND inside the pod (no "&", no nohup needed) —
    see run_kubectl_exec_background() for why launching the exec
    CONNECTION itself non-blockingly on the host side (via Popen) is
    more reliable than trying to detach a background process inside
    the container.
    """
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Starting memory stress on {pod_name}")
    print(f"  Allocating ~{mb}MB for {duration_seconds} seconds")
    print(f"  This simulates a gradual memory leak...")

    byte_count = mb * 1024 * 1024
    shell_memory_stress = (
        f"data=$(head -c {byte_count} /dev/zero | tr '\\0' 'a'); "
        f"sleep {duration_seconds}"
    )

    cmd = [
        "kubectl", "exec", pod_name, "-n", NAMESPACE, "--",
        "sh", "-c", shell_memory_stress
    ]

    success, error_msg = run_kubectl_exec_background(cmd, pod_name)

    if success:
        print(f"  ✅ Memory stress started — holding {mb}MB for {duration_seconds} seconds")
        print(f"  Watch your collector.py terminal for memory spike on {pod_name}")
    else:
        print(f"  ⚠️  Memory stress failed quickly ({error_msg.strip() if error_msg else 'unknown error'}) "
              f"— this pod may not even have sh/head/tr. Trying CPU stress as a fallback instead...")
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