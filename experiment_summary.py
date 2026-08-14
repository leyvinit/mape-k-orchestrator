# experiment_summary.py
# Automatically parses healing_log.txt and generates
# a summary of all experiments for the thesis.
# Run this anytime: python experiment_summary.py

import re
from datetime import datetime

HEALING_LOG = "execute/healing_log.txt"

def parse_log():
    """Reads healing_log.txt and extracts all healing events."""
    try:
        with open(HEALING_LOG, "r", encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        print("No healing log found. Run the orchestrator first.")
        return []

    # Split into individual events by separator
    events = []
    blocks = content.split("─" * 60)

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        event = {}

        # Extract each field
        for line in block.split("\n"):
            line = line.strip()
            if "Timestamp" in line:
                event["timestamp"] = line.split(":", 1)[1].strip()
            elif "Pod" in line and "target" not in line.lower():
                event["pod"] = line.split(":", 1)[1].strip()
            elif "Action" in line:
                event["action"] = line.split(":", 1)[1].strip()
            elif "Priority" in line:
                event["priority"] = line.split(":", 1)[1].strip()
            elif "Reason" in line:
                event["reason"] = line.split(":", 1)[1].strip()
            elif "Detection Time" in line:
                val = line.split(":", 1)[1].strip().replace("sec", "").strip()
                try:
                    event["detection_time"] = float(val)
                except:
                    event["detection_time"] = None
            elif "Recovery Time" in line:
                val = line.split(":", 1)[1].strip().replace("sec", "").strip()
                try:
                    event["recovery_time"] = float(val)
                except:
                    event["recovery_time"] = None
            elif "Status" in line:
                event["status"] = line.split(":", 1)[1].strip()

        if "pod" in event and "action" in event:
            events.append(event)

    return events


def print_summary(events):
    """Prints a formatted experiment summary."""

    if not events:
        print("No healing events found in log.")
        return

    # Calculate statistics
    total = len(events)
    successes = [e for e in events if e.get("status") == "SUCCESS"]
    failures = [e for e in events if e.get("status") == "FAILED"]
    skipped = [e for e in events if e.get("status") == "SKIPPED"]

    success_rate = len(successes) / total * 100 if total > 0 else 0

    detection_times = [
        e["detection_time"] for e in events
        if e.get("detection_time") is not None and e["detection_time"] > 0
    ]

    recovery_times = [
        e["recovery_time"] for e in events
        if e.get("recovery_time") is not None and e["recovery_time"] > 0
    ]

    avg_detection = sum(detection_times) / len(detection_times) if detection_times else 0
    avg_recovery = sum(recovery_times) / len(recovery_times) if recovery_times else 0

    # Count by action type
    action_counts = {}
    for e in events:
        action = e.get("action", "unknown")
        action_counts[action] = action_counts.get(action, 0) + 1

    # Count unique pods healed
    unique_pods = set(e.get("pod", "") for e in successes)

    print("=" * 60)
    print("  MAPE-K ORCHESTRATOR — EXPERIMENT SUMMARY")
    print(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    print(f"\n  OVERALL RESULTS")
    print(f"  {'─'*40}")
    print(f"  Total healing events     : {total}")
    print(f"  Successful               : {len(successes)}")
    print(f"  Failed                   : {len(failures)}")
    print(f"  Skipped (already healed) : {len(skipped)}")
    print(f"  Success rate             : {success_rate:.1f}%")
    print(f"  Unique pods healed       : {len(unique_pods)}")

    print(f"\n  TIMING METRICS")
    print(f"  {'─'*40}")
    if detection_times:
        print(f"  Avg detection time  : {avg_detection:.1f} sec")
        print(f"  Min detection time  : {min(detection_times):.1f} sec")
        print(f"  Max detection time  : {max(detection_times):.1f} sec")
    else:
        print(f"  Detection time      : not recorded")

    if recovery_times:
        print(f"  Avg recovery time   : {avg_recovery:.1f} sec")
        print(f"  Min recovery time   : {min(recovery_times):.1f} sec")
        print(f"  Max recovery time   : {max(recovery_times):.1f} sec")
    else:
        print(f"  Recovery time       : not recorded")

    print(f"\n  ACTIONS TAKEN")
    print(f"  {'─'*40}")
    for action, count in sorted(action_counts.items()):
        print(f"  {action:<30} : {count}")

    print(f"\n  RECENT HEALING EVENTS (last 5)")
    print(f"  {'─'*40}")
    for e in events[-5:]:
        status_icon = "✅" if e.get("status") == "SUCCESS" else "❌" if e.get("status") == "FAILED" else "⏭️"
        print(f"  {status_icon} {e.get('timestamp','?')} | {e.get('pod','?')[:35]:<35} | {e.get('action','?')}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    events = parse_log()
    print_summary(events)