"""Reevaluate saved observe-mode telemetry without running MuJoCo or ACT."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .grasp_monitor import GraspMonitor


def replay(samples, initial_position, budget_exhausted=True):
    monitor = GraspMonitor(initial_position)
    timestamp, position = 0., initial_position
    for sample in samples:
        target = sample["gripper_target_rad"]
        monitor.before_command(timestamp, position, target)
        timestamp = sample["time_s"]
        position = sample["gripper_position_rad"]
        monitor.observe_sample(timestamp, position, sample["gripper_speed_rad_s"], target)
    return monitor.finish(budget_exhausted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing result.json and guard traces")
    parser.add_argument("--initial-position", type=float,
                        help="Initial position in radians for older traces without that field")
    args = parser.parse_args()
    report = json.loads((args.run / "result.json").read_text())
    if report.get("grasp_guard_mode") != "observe":
        parser.error("Use an observe-mode run. Stop mode changes subsequent actions.")
    counts = Counter()
    for row in report["results"]:
        saved = row["grasp_guard"]
        initial = saved.get("initial_gripper_position_rad", args.initial_position)
        if initial is None:
            parser.error("This trace requires --initial-position (0 for the original E5 scenes).")
        samples = json.loads((args.run / saved["trace_file"]).read_text())
        result = replay(samples, initial, saved["budget_exhausted"])
        label = result["failure"] or result["phase"]
        counts[label] += 1
        inferred = next((e["time_s"] for e in result["events"] if e["event"] == "grasp_inferred"), None)
        print(f"{row['scene']}: {label} | inferred_at={inferred} | sim_lifted={row['lifted']} | {row['status']}")
    print(json.dumps(dict(counts), indent=2))


if __name__ == "__main__":
    main()
