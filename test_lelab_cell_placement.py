from threading import Event
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi import HTTPException

from act_pick_and_place_test import JOINTS
from lelab_cell_placement import PlacementSession, SessionRequest, check_checkpoint


class PlacementTests(TestCase):
    def setUp(self):
        self.robot = Mock()
        self.robot.get_observation.return_value = {f"{joint}.pos": 0.0 for joint in JOINTS}
        self.policy = Mock()
        self.opener = Mock(return_value=(self.policy, self.robot, "cpu"))
        self.session = PlacementSession(self.opener)
        self.options = SessionRequest(robot="so-arm-101", job="model", step=0, return_home=False)

    def wait_for(self, phase):
        deadline = monotonic() + 2
        while monotonic() < deadline:
            status = self.session.status()
            if status["phase"] == phase:
                return status
            sleep(.01)
        self.fail(f"Expected {phase}: {self.session.status()}")

    def stop(self):
        worker = self.session.stop()
        if worker:
            worker.join(2)

    @patch("lelab_cell_placement.run", return_value={"grasped": True, "retries_used": 0})
    def test_coordinates_share_one_model_and_robot(self, rollout):
        self.session.start({}, None, self.options)
        try:
            self.wait_for("ready")
            for cell in ("A1", "C3", "A1"):
                self.session.move(cell)
                self.assertEqual(self.wait_for("ready")["result"]["cell"], cell)
        finally:
            self.stop()
        self.assertEqual([args.args[0] for args in self.policy.set_target.call_args_list], ["A1", "C3", "A1"])
        self.assertEqual(rollout.call_count, 3)
        self.opener.assert_called_once()
        self.robot.connect.assert_called_once_with(calibrate=False)
        self.robot.disconnect.assert_called_once()

    @patch("lelab_cell_placement.return_to")
    def test_stop_interrupts_motion_and_skips_return(self, return_to):
        entered = Event()
        release = Event()

        def rollout(*args, check_stop, **kwargs):
            entered.set()
            release.wait(2)
            check_stop()

        self.options.return_home = True
        with patch("lelab_cell_placement.run", side_effect=rollout):
            self.session.start({}, None, self.options)
            try:
                self.wait_for("ready")
                self.session.move("B2")
                self.assertTrue(entered.wait(2))
                with self.assertRaises(HTTPException):
                    self.session.move("C3")
                self.session.stop()
                release.set()
                self.wait_for("idle")
            finally:
                release.set()
                self.stop()
        return_to.assert_not_called()
        self.robot.disconnect.assert_called_once()

    def test_checkpoint_requires_goal_values_and_matching_cameras(self):
        config = {"type": "act", "input_features": {
            "observation.state": {"shape": [8]}, "observation.images.camera1": {"shape": [3, 480, 640]},
        }}
        profile = {"cameras": [{"name": "camera1", "width": 480, "height": 640,
                                "rotation": 90, "type": "opencv", "camera_index": 0}]}
        check_checkpoint(config, profile)
        profile["cameras"][0]["rotation"] = 0
        with self.assertRaisesRegex(ValueError, "resolution"):
            check_checkpoint(config, profile)
        config["input_features"]["observation.state"]["shape"] = [6]
        with self.assertRaisesRegex(ValueError, "goal_col"):
            check_checkpoint(config, profile)
