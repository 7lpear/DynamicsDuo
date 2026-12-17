"""Real-robot ACT retry loop checks with a simulated gripper and scripted policy."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from types import SimpleNamespace

from act_pick_and_place_test import (GRIPPER, JOINTS, RealGraspMonitor, goal_values, lelab_busy,
                                    main, replay, return_to, run, select_cameras)

OPEN, CLOSE = 20., 1.5


class Clock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Robot:
    """The gripper follows its target, but a held cube stops it at 6."""

    def __init__(self, cube_from_attempt):
        self.cube_from_attempt = cube_from_attempt
        self.attempt = 1
        self.position = CLOSE
        self.sent = []

    def get_observation(self):
        return {f"{joint}.pos": 0. for joint in JOINTS} | {GRIPPER: self.position}

    def send_action(self, action):
        self.sent.append(action)
        target = action[GRIPPER]
        holds_cube = self.attempt >= self.cube_from_attempt
        self.position = max(target, 6.) if holds_cube and target < 6. else target


class Policy:
    """Opens for 0.5 s, then closes and keeps closed."""

    def __init__(self, robot):
        self.robot, self.frame, self.resets = robot, 0, 0

    def reset(self):
        self.resets += 1
        self.frame = 0
        if self.resets > 1:
            self.robot.attempt += 1

    def act(self, observation):
        self.frame += 1
        return {f"{joint}.pos": 0. for joint in JOINTS} | {GRIPPER: OPEN if self.frame <= 15 else CLOSE}


def rollout(cube_from_attempt, retries, guard="retry", seconds=3.):
    clock, robot = Clock(), Robot(cube_from_attempt)
    policy, logs = Policy(robot), []
    result = run(robot, policy, fps=30, attempt_frames=round(seconds * 30), retries=retries, guard=guard,
                 clock=clock, sleep=clock.sleep, log=logs.append)
    return result, policy, logs


class Tests(unittest.TestCase):
    def test_first_grasp_needs_no_retry(self):
        result, policy, _ = rollout(cube_from_attempt=1, retries=5)
        self.assertTrue(result["grasped"])
        self.assertEqual(result["retries_used"], 0)
        self.assertEqual(policy.resets, 1)

    def test_empty_grasps_retry_until_the_cube_is_held(self):
        result, policy, logs = rollout(cube_from_attempt=4, retries=5)
        self.assertTrue(result["grasped"])
        self.assertEqual(result["retries_used"], 3)
        self.assertEqual([a["failure"] for a in result["attempts"]], ["empty_grasp"] * 3 + [None])
        self.assertEqual(policy.resets, 4)
        self.assertIn("empty grasp: retry 3/5 from the current pose", logs)

    def test_five_retries_then_stop(self):
        result, policy, logs = rollout(cube_from_attempt=99, retries=5)
        self.assertFalse(result["grasped"])
        self.assertTrue(result["stopped_on_empty_grasp"])
        self.assertEqual(result["retries_used"], 5)
        self.assertEqual(len(result["attempts"]), 6)
        self.assertEqual(policy.resets, 6)
        self.assertIn("empty grasp: no retries left (5); holding the current pose", logs)

    def test_observe_mode_never_retries(self):
        result, policy, _ = rollout(cube_from_attempt=99, retries=5, guard="observe")
        self.assertEqual(result["retries_used"], 0)
        self.assertEqual(result["attempts"][0]["failure"], "empty_grasp")
        self.assertEqual(policy.resets, 1)

    def test_attempt_budget_ends_the_run(self):
        result, policy, _ = rollout(cube_from_attempt=1, retries=5, seconds=2.)
        self.assertEqual(len(policy.robot.sent), 60)
        self.assertTrue(result["attempts"][0]["budget_exhausted"])

    def test_close_without_opening_first_is_not_checked(self):
        positions, targets = [CLOSE] * 60, [CLOSE] * 60
        self.assertEqual(replay(positions, targets, 30)["phase"], "approach")

    def test_partial_close_command_is_inconclusive(self):
        positions = [OPEN] * 10 + [5.4] * 50
        targets = [OPEN] * 10 + [5.4] * 50
        self.assertEqual(replay(positions, targets, 30)["phase"], "inconclusive")

    def test_positions_between_thresholds_are_inconclusive(self):
        positions = [OPEN] * 10 + [4.2] * 50
        targets = [OPEN] * 10 + [CLOSE] * 50
        report = replay(positions, targets, 30)
        self.assertEqual(report["phase"], "inconclusive")
        self.assertIsNone(report["failure"])

    def test_monitor_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            RealGraspMonitor(0., "retry")

    def test_lelab_activity_blocks_the_rollout(self):
        with patch("act_pick_and_place_test.lelab_busy", return_value="inference"), \
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--retries", "5"])

    def test_lelab_not_running_is_not_busy(self):
        self.assertIsNone(lelab_busy("http://127.0.0.1:9"))


    def test_return_moves_in_a_straight_line_to_the_start(self):
        clock, robot = Clock(), Robot(cube_from_attempt=1)
        robot.get_observation = lambda: {f"{joint}.pos": 10. for joint in JOINTS}
        start = {f"{joint}.pos": 0. for joint in JOINTS}
        return_to(robot, start, seconds=2., fps=50., clock=clock, sleep=clock.sleep)
        self.assertEqual(len(robot.sent), 100)
        self.assertAlmostEqual(robot.sent[49]["elbow_flex.pos"], 5.)
        self.assertEqual(robot.sent[-1], start)
        self.assertAlmostEqual(clock.now, 2.)

    def test_smolvla_skips_cameras_the_rig_lacks(self):
        self.assertEqual(select_cameras("smolvla", ["camera1", "camera2", "camera3"], ["camera1", "camera3"]),
                         (["camera1", "camera3"], ["camera2"]))

    def test_goal_follows_the_state_size(self):
        joints, with_goal = SimpleNamespace(shape=(6,)), SimpleNamespace(shape=(8,))
        self.assertEqual(goal_values("act", with_goal, "B2"), (0., 0.))
        self.assertEqual(goal_values("act", with_goal, "C3"), (1., 1.))
        self.assertEqual(goal_values("act", joints, None), ())
        self.assertEqual(goal_values("smolvla", joints, "C3"), ())  # the sentence carries the cell
        for policy, feature, target in (("act", with_goal, None), ("act", joints, "C3"),
                                        ("act", SimpleNamespace(shape=(7,)), "C3"), ("act", None, None)):
            with self.subTest(feature=feature, target=target), self.assertRaises(ValueError):
                goal_values(policy, feature, target)

    def test_act_needs_every_camera(self):
        with self.assertRaises(ValueError):
            select_cameras("act", ["camera1", "camera2"], ["camera1"])

    def test_slow_inference_does_not_rush_the_next_actions(self):
        clock, robot = Clock(), Robot(cube_from_attempt=1)
        policy, sent_at = Policy(robot), []
        act = policy.act

        def slow_act(observation):
            if policy.frame == 10:
                clock.now += 1.  # one chunk inference takes a second
            return act(observation)

        policy.act = slow_act
        send = robot.send_action
        robot.send_action = lambda action: (sent_at.append(clock.now), send(action))
        run(robot, policy, fps=30, attempt_frames=40, retries=0, clock=clock, sleep=clock.sleep, log=lambda _: None)
        gaps = [b - a for a, b in zip(sent_at, sent_at[1:])]
        self.assertAlmostEqual(max(gaps), 1. + 1 / 30, places=6)
        self.assertTrue(all(abs(gap - 1 / 30) < 1e-9 for gap in gaps[11:]))


class MainTests(unittest.TestCase):
    def launch(self, run_effect, *extra, inputs=("B2", "q")):
        robot = Mock()
        robot.get_observation.return_value = {f"{joint}.pos": 1. for joint in JOINTS} | {GRIPPER: 2.}
        with tempfile.TemporaryDirectory() as folder:
            profile = Path(folder) / "profile.json"
            profile.write_text(json.dumps({"follower_port": "/dev/null", "follower_config": "arm.json", "cameras": []}))
            out = Path(folder) / "out"
            with patch("act_pick_and_place_test.lelab_busy", return_value=None), \
                    patch("act_pick_and_place_test.resolve_policy", return_value=Path(folder)), \
                    patch("act_pick_and_place_test.ChunkPolicy") as policy, \
                    patch("act_pick_and_place_test.make_robot", return_value=robot), \
                    patch("act_pick_and_place_test.run", side_effect=run_effect) as rollout, \
                    patch("act_pick_and_place_test.return_to") as home, \
                    patch("builtins.input", side_effect=inputs), \
                    patch("builtins.print"):
                policy.return_value.cameras = []
                policy.return_value.skipped_cameras = []
                policy.return_value.config.type = "act"
                main(["--device", "cpu", "--profile", str(profile), "--out", str(out), *extra])
                results = [json.loads(path.read_text()) for path in sorted(out.glob("*.json"))]
        robot.connect.assert_called_once()
        robot.disconnect.assert_called_once()
        policy.assert_called_once()
        self.assertEqual(rollout.call_count, len(results))
        self.assertEqual([call.args[0] for call in policy.return_value.set_target.call_args_list],
                         [result["target"] for result in results])
        return home, results

    def test_finished_run_returns_to_the_start(self):
        home, (result,) = self.launch([dict(grasped=True, retries_used=0)])
        home.assert_called_once()
        self.assertEqual(home.call_args.args[1], {f"{joint}.pos": 1. for joint in JOINTS} | {GRIPPER: 2.})
        self.assertTrue(result["returned_to_initial_position"])

    def test_target_sets_the_goal_and_sentence(self):
        _, (result,) = self.launch([dict(grasped=True, retries_used=0)], "--target", "C3", inputs=("q",))
        self.assertEqual(result["target"], "C3")
        self.assertTrue(result["task"].endswith("in cell C3."))

    def test_ctrl_c_holds_without_returning(self):
        home, (result,) = self.launch(KeyboardInterrupt)
        home.assert_not_called()
        self.assertTrue(result["interrupted"])

    def test_no_return_flag_stays_put(self):
        home, _ = self.launch([dict(grasped=False, retries_used=5)], "--no-return")
        home.assert_not_called()

    def test_multiple_targets_share_one_connection_and_reject_invalid_input(self):
        home, results = self.launch([dict(grasped=True, retries_used=0)] * 3,
                                    inputs=("D1", " a1 ", "C3", "a1", EOFError))
        self.assertEqual([result["target"] for result in results], ["A1", "C3", "A1"])
        self.assertEqual(home.call_count, 3)


if __name__ == "__main__":
    unittest.main()
