"""Grasp state-machine and local action-chunk cancellation regressions."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from .control import CHANNELS, finish_frames
from .grasp_guard import GraspGuard
from .act_rollout import PlacementPolicy


class GraspGuardChecks(unittest.TestCase):
    def setUp(self):
        self.data = SimpleNamespace(time=0., qpos=np.zeros(6), qvel=np.zeros(6), ctrl=np.zeros(6))
        self.data.qpos[-1] = .35
        indices = {"follower_" + n: i for i, n in enumerate(CHANNELS)}
        self.model = SimpleNamespace(
            joint=lambda name: SimpleNamespace(qposadr=[indices[name]], dofadr=[indices[name]]),
            actuator=lambda name: SimpleNamespace(id=indices[name]),
            actuator_ctrlrange=np.tile([-.174533, 1.74533], (6, 1)))
        self.close = np.array([0., 0., 0., 0., 0., -.08])
        self.open = np.array([0., 0., 0., 0., 0., .1])

    def tick(self, guard, count=1):
        for _ in range(count):
            self.data.time += 1 / 30
            guard.observe()

    def test_initial_closed_gripper_does_not_start_verification(self):
        self.data.qpos[-1] = 0.
        guard = GraspGuard(self.model, self.data, "observe")
        guard.before_action(np.array([0., 0., 0., 0., 0., .012]))
        self.tick(guard, 30)
        self.assertEqual(guard.phase, "approach")
        self.assertIsNone(guard.failure)
        self.data.qpos[-1] = .35
        guard.before_action(np.array([0., 0., 0., 0., 0., .35]))
        guard.before_action(self.close)
        self.assertEqual(guard.phase, "verify_grasp")
        self.assertGreaterEqual(guard.started, .99)

    def close_gripper(self, guard, position):
        guard.before_action(self.close)
        self.data.ctrl[-1] = self.close[-1]
        self.data.qpos[-1] = position

    def test_empty_grasp_times_out_and_observe_does_not_stop(self):
        for mode in ("observe", "stop"):
            with self.subTest(mode=mode):
                self.data.time = 0.
                self.data.qpos[-1] = .35
                guard = GraspGuard(self.model, self.data, mode)
                self.close_gripper(guard, -.08)
                self.tick(guard, 26)
                self.assertEqual(guard.failure, "empty_grasp")
                self.assertEqual(guard.stopped, mode == "stop")

    def test_motion_and_transient_gap_do_not_count_as_a_grasp(self):
        guard = GraspGuard(self.model, self.data, "stop")
        self.close_gripper(guard, -.05)
        self.data.qvel[-1] = -.3
        self.tick(guard, 4)
        self.assertEqual(guard.phase, "verify_grasp")
        self.data.qvel[-1] = 0.
        self.tick(guard, 2)
        self.data.qpos[-1] = -.08
        self.tick(guard)
        self.data.qpos[-1] = -.05
        self.tick(guard, 2)
        self.assertEqual(guard.phase, "verify_grasp")
        self.tick(guard)
        self.assertEqual(guard.phase, "grasp_inferred")

    def test_ambiguous_gap_at_timeout_does_not_stop(self):
        guard = GraspGuard(self.model, self.data, "stop")
        self.close_gripper(guard, -.07)
        self.tick(guard, 26)
        self.assertEqual(guard.phase, "inconclusive")
        self.assertIsNone(guard.failure)
        self.assertFalse(guard.stopped)

    def test_gap_loss_after_first_grasp_does_not_stop(self):
        guard = GraspGuard(self.model, self.data, "stop")
        self.close_gripper(guard, -.05)
        self.tick(guard, 3)
        self.data.qpos[-1] = -.08
        self.tick(guard, 7)
        self.assertIsNone(guard.failure)
        self.assertFalse(guard.stopped)

    def test_budget_end_and_missing_close_are_explicit(self):
        guard = GraspGuard(self.model, self.data, "stop")
        guard.before_action(self.close)
        report = guard.finish(budget_exhausted=True)
        self.assertEqual(report["phase"], "inconclusive")
        self.assertFalse(report["stopped"])
        guard = GraspGuard(self.model, self.data, "observe")
        report = guard.finish(budget_exhausted=True)
        self.assertEqual(report["events"][-1]["event"], "no_close_detected")
        self.assertFalse(report["stopped"])

    def test_successful_grasp_keeps_original_chunk(self):
        policy = PlacementPolicy.__new__(PlacementPolicy)
        policy.policy = Mock()
        chunk = np.tile(self.close, (30, 1))
        chunk[:, 0] = .2
        policy.commands = Mock(return_value=chunk)
        sent = []

        def advance(model, data, target, occupied, actions, *, criterion, stone):
            for action in actions:
                sent.append(action.copy())
                data.ctrl[:] = action
                data.qpos[-1] = -.05
                data.time += 1 / 30
                yield data.time
            return dict(status="placed", success=True)

        with patch("sim.act_rollout.action_frames", side_effect=advance):
            result = policy.rollout(self.model, self.data, None, "E5", {}, 12, grasp_guard="stop")
        self.assertIsNone(result["grasp_guard"]["failure"])
        policy.commands.assert_called_once()
        self.assertEqual(len(sent), 12)
        np.testing.assert_array_equal(np.array(sent), chunk[:12])

    def test_stop_cancels_local_chunk_before_next_inference(self):
        policy = PlacementPolicy.__new__(PlacementPolicy)
        policy.policy = Mock()
        policy.commands = Mock(return_value=np.tile(self.close, (30, 1)))

        def advance(model, data, target, occupied, actions, *, criterion, stone):
            for action in actions:
                data.ctrl[:] = action
                data.qpos[-1] = action[-1]
                data.time += 1 / 30
                yield data.time
            return dict(status="grasp_failed", success=False)

        with patch("sim.act_rollout.action_frames", side_effect=advance):
            result = policy.rollout(self.model, self.data, None, "E5", {}, 60, grasp_guard="stop")
        self.assertEqual(result["status"], "grasp_guard_stopped")
        self.assertEqual(result["grasp_guard"]["failure"], "empty_grasp")
        self.assertLess(result["grasp_guard"]["executed_frames"], 30)
        policy.commands.assert_called_once()
        np.testing.assert_array_equal(self.data.ctrl, self.data.qpos)


    def test_game_caps_empty_grasp_retries_at_three_using_the_active_stone(self):
        policy = PlacementPolicy.__new__(PlacementPolicy)
        policy.policy = Mock()
        closed = np.tile(self.close, (30, 1))
        reopen_then_close = np.vstack((np.array([0., 0., 0., 0., 0., .35]), closed[:-1]))
        policy.commands = Mock(side_effect=[closed, reopen_then_close, reopen_then_close, reopen_then_close])
        seen = []

        def advance(model, data, target, occupied, actions, *, criterion, stone):
            seen.append(stone)
            for action in actions:
                data.ctrl[:] = action
                data.qpos[-1] = action[-1]
                data.time += 1 / 30
                yield data.time
            return dict(status="grasp_failed", success=False)

        with patch("sim.act_rollout.mujoco.Renderer", return_value=nullcontext()), \
                patch("sim.act_rollout.action_frames", side_effect=advance):
            stream = policy.placement_frames(self.model, self.data, "B2", {}, "at_B2")
            result = finish_frames(stream)
        self.assertEqual(seen, ["at_B2"] * 4)
        self.assertEqual(policy.commands.call_count, 4)
        self.assertEqual(result["status"], "grasp_guard_stopped")
        self.assertEqual(result["grasp_guard"]["retries"], 3)
        self.assertEqual(result["grasp_guard"]["first_attempt"]["failure"], "empty_grasp")
        self.assertEqual([attempt["failure"] for attempt in result["grasp_guard"]["intermediate_attempts"]],
                         ["empty_grasp", "empty_grasp"])
        self.assertNotIn("_guard_samples", result)
        self.assertNotIn("_previous_guard_samples", result)


if __name__ == "__main__":
    unittest.main()
