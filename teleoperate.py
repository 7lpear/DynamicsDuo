"""SO-101 teleoperation using existing calibration only; never recalibrate."""

import argparse
from contextlib import ExitStack
import time


def disconnect_bus(bus):
    if bus.is_connected:
        bus.disconnect(disable_torque=False)


def prepare_calibration(arms, restore):
    mismatched = []
    with ExitStack() as connections:
        for arm in arms:
            bus = arm.bus
            if set(arm.calibration) != set(bus.motors):
                raise RuntimeError(f"Missing or incomplete saved calibration for {arm.id!r}.")
            for name, motor in bus.motors.items():
                saved = arm.calibration[name]
                if saved.id != motor.id or not 0 <= saved.range_min < saved.range_max <= 4095:
                    raise RuntimeError(f"Invalid saved calibration for {arm.id!r}, motor {name}.")
            connections.callback(disconnect_bus, bus)
            bus.connect()
            if not bus.is_calibrated:
                mismatched.append(arm)

        if mismatched and not restore:
            ids = ", ".join(arm.id for arm in mismatched)
            raise RuntimeError(
                f"Motor calibration differs from the saved files for: {ids}. "
                "Verify both physical USB ports and that the saved files belong to these arms "
                "before restoring calibration with teleoperate.py."
            )
        for arm in mismatched:
            arm.bus.disable_torque()
            arm.bus.write_calibration(arm.calibration)
            if not arm.bus.is_calibrated:
                raise RuntimeError(f"Could not verify restored calibration for {arm.id!r}.")
            print(f"Restored saved calibration for {arm.id}.")


def prompt_com_number(role, other_port):
    while True:
        entry = input(f"{role} COM number (e.g. 13): ").strip().upper().removeprefix("COM")
        try:
            port = int(entry)
        except ValueError:
            port = 0
        if port > 0 and port != other_port:
            return port
        print("Enter a positive COM number different from the other arm's port.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follower", type=int, help="Follower COM number (prompts if omitted)")
    parser.add_argument("--leader", type=int, help="Leader COM number (prompts if omitted)")
    parser.add_argument("--follower-id", default="gomoku_follower_v2")
    parser.add_argument("--leader-id", default="gomoku_leader")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true",
                      help="Read and compare both motor calibrations, then exit without teleoperation")
    mode.add_argument("--restore-saved-calibration", action="store_true",
                      help="Write the saved calibration to mismatched motors and exit without teleoperation")
    args = parser.parse_args()
    ports = [port for port in (args.follower, args.leader) if port is not None]
    if any(port <= 0 for port in ports) or len(ports) != len(set(ports)):
        parser.error("Use different positive COM numbers for follower and leader.")
    if args.follower is None:
        args.follower = prompt_com_number("Follower", args.leader)
    if args.leader is None:
        args.leader = prompt_com_number("Leader", args.follower)

    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    follower = SO101Follower(SO101FollowerConfig(
        port=f"COM{args.follower}", id=args.follower_id, use_degrees=False,
    ))
    leader = SO101Leader(SO101LeaderConfig(
        port=f"COM{args.leader}", id=args.leader_id, use_degrees=False,
    ))
    prepare_calibration((leader, follower), args.restore_saved_calibration)
    if args.check_only:
        print("Both motor calibrations match the saved files.")
        return
    if args.restore_saved_calibration:
        print("Motor calibration matches the saved files. Run again to teleoperate.")
        return
    try:
        leader.connect(calibrate=False)
        follower.connect(calibrate=False)
        print("Teleoperation running with saved calibration. Press Ctrl+C to stop.")
        while True:
            started = time.perf_counter()
            follower.send_action(leader.get_action())
            time.sleep(max(0, 1 / 30 - (time.perf_counter() - started)))
    finally:
        try:
            if follower.bus.is_connected:
                follower.disconnect()
        finally:
            if leader.bus.is_connected:
                leader.disconnect()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Teleoperation stopped.")
    except EOFError:
        raise SystemExit("COM input unavailable. Pass --follower and --leader explicitly.") from None
    except ConnectionError as exc:
        message = str(exc).strip()
        if isinstance(exc.__cause__, OSError):
            message += f"\nSerial port error: {exc.__cause__}"
        raise SystemExit(message) from None
    except RuntimeError as exc:
        raise SystemExit(str(exc).strip()) from None
