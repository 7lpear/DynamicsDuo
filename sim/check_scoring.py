"""Target-cell scoring keeps separation/stability checks and preserves strict replay scoring."""

import unittest
from unittest.mock import patch

import mujoco

from .scene import load_scene
from .scoring import PlacementJudge


class CellGoalChecks(unittest.TestCase):
    def setUp(self):
        self.model, self.data = load_scene()
        self.target = self.data.site("B2").xpos.copy()

    def position(self, offset_x, height_offset):
        self.data.joint("stone_free").qpos[:] = [self.target[0] + offset_x, self.target[1],
                                               self.target[2] + height_offset, 1, 0, 0, 0]
        self.data.joint("stone_free").qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def test_cell_placement_accepts_off_center_and_raised_cube_without_requiring_lift(self):
        self.position(.004, .001)
        for criterion, expected in (("precise", False), ("target_cell", True)):
            judge = PlacementJudge(self.model, self.data, criterion=criterion)
            # Contact detection is independent of the position/stability policy being checked.
            with patch.object(judge, "contacts", return_value={judge.floor}):
                result = judge.result("B2", (), "stone", lifted=False)
                self.assertEqual(result["success"], expected)

    def test_cube_overlapping_cell_boundary_is_rejected(self):
        judge = PlacementJudge(self.model, self.data, criterion="target_cell")
        self.position(judge.half_cell[0] - .003, 0.)
        with patch.object(judge, "contacts", return_value={judge.floor}):
            self.assertEqual(judge.seating_details("stone")["nearest"], "B2")
            self.assertFalse(judge.seating_details("stone")["within_cell"])
            self.assertFalse(judge.result("B2", (), "stone", lifted=True)["success"])

    def test_unreleased_or_moving_cube_is_rejected(self):
        self.position(0., 0.)
        judge = PlacementJudge(self.model, self.data, criterion="target_cell")
        with patch.object(judge, "contacts", return_value={judge.floor}):
            with patch.object(judge, "finger_contacts", return_value=judge.fingers):
                self.assertFalse(judge.result("B2", (), "stone", lifted=True)["success"])
            self.data.joint("stone_free").qvel[0] = .1
            self.assertFalse(judge.result("B2", (), "stone", lifted=True)["success"])


if __name__ == "__main__":
    unittest.main()
