"""Check the default workcell without opening a window or connecting hardware."""

import unittest
from itertools import product

import mujoco
import numpy as np

from .game import CELLS
from .placement import Placer
from .scene import CAMERAS, board_cells, load_scene


class SceneChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.home = load_scene()

    def setUp(self):
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = self.home.qpos
        self.data.ctrl[:] = self.home.ctrl
        mujoco.mj_forward(self.model, self.data)

    def test_camera_mounts(self):
        d = self.data
        self.assertEqual(tuple(self.model.cam(i).name for i in range(self.model.ncam)), CAMERAS)
        with self.assertRaises(KeyError):
            self.model.body("camera2_mount")
        poses = d.cam_xpos.copy()
        d.joint("follower_wrist_roll").qpos[:] += .5
        mujoco.mj_forward(self.model, d)
        for name in ("camera1", "camera3"):
            np.testing.assert_allclose(d.cam(name).xpos, poses[self.model.cam(name).id])

    def test_table_dimensions_and_supported_fixtures(self):
        m, d = self.model, self.data
        top = m.geom("table").size
        center = d.geom("table").xpos
        np.testing.assert_allclose(2 * top, [.600, .400, .020])
        np.testing.assert_allclose(m.geom("table").rgba, [.93, .93, .92, 1])
        surface = center[2] + top[2]
        ground = d.geom("floor").xpos[2] + m.geom("floor").size[2]
        self.assertAlmostEqual(surface, 0.)
        self.assertAlmostEqual(surface - ground, .250)
        for i, j in product(range(2), repeat=2):
            leg = f"table_leg_{i}_{j}"
            z, half = d.geom(leg).xpos[2], m.geom(leg).size[2]
            np.testing.assert_allclose([z-half, z+half], [ground, center[2]-top[2]])
        for body, half_xy in [("gomoku_board", [.075, .075]), ("supply_tray", [.050, .040]),
                              ("camera1_stand", [.055, .048]), ("camera3_stand", [.055, .048])]:
            pose = d.body(body)
            with self.subTest(body=body):
                self.assertAlmostEqual(pose.xpos[2], surface)
                reach = np.abs(pose.xmat.reshape(3, 3)[:2, :2]) @ half_xy
                clearance = top[:2] - abs(pose.xpos[:2] - center[:2]) - reach
                self.assertTrue(np.all(clearance >= .005), clearance)

    def test_both_cameras_frame_the_board_and_loaded_tray(self):
        m, d = self.model, self.data
        stones = [m.body(i).name for i in range(m.nbody)
                  if m.body(i).name == "stone" or m.body(i).name.startswith("stock_")]
        self.assertEqual(stones, ["stone"])
        np.testing.assert_allclose(m.geom("tray_surface").rgba, [.89, .89, .89, 1])
        points = list(product([-.075, .075], [-.075, .075], [0, .010]))
        tray = d.body("supply_tray")
        for corner in product([-.050, .050], [-.040, .040], [0, .0054]):
            points.append(tray.xpos + tray.xmat.reshape(3, 3) @ corner)
        for stone in stones:
            pose = d.geom(stone)
            for corner in product([-.006, .006], repeat=3):
                points.append(pose.xpos + pose.xmat.reshape(3, 3) @ corner)
        for cell in board_cells(m):
            points.append([*d.site(cell).xpos[:2], .075])
        for name in CAMERAS:
            cam = d.cam(name)
            local = (points - cam.xpos) @ cam.xmat.reshape(3, 3)
            half_height = -local[:, 2] * np.tan(np.deg2rad(m.cam(name).fovy.item()/2))
            with self.subTest(camera=name):
                self.assertEqual(m.body(name + "_stand").geomnum.item(), 1)
                self.assertEqual(m.body(name + "_mount").parentid, m.body(name + "_stand").id)
                # Leave room for pose differences at capture resolution (640 x 480).
                self.assertTrue(np.all(abs(local[:, 0]) < (310 / 240) * half_height))
                self.assertTrue(np.all(abs(local[:, 1]) < (230 / 240) * half_height))

    def test_printed_arm_parts_are_white_and_motors_remain_dark(self):
        plastic, motors = [], []
        for i in range(self.model.ngeom):
            geom = self.model.geom(i)
            if (geom.type.item() != mujoco.mjtGeom.mjGEOM_MESH or geom.group.item() == 3
                    or not self.model.body(geom.bodyid.item()).name.startswith("follower_")):
                continue
            name = self.model.mesh(geom.dataid.item()).name
            (motors if name.startswith("sts3215") else plastic).append(geom.rgba.copy())
        self.assertTrue(plastic and motors)
        np.testing.assert_allclose(plastic, np.tile([.92, .92, .90, 1], (len(plastic), 1)), atol=1e-6)
        np.testing.assert_allclose(motors, np.tile([.16, .16, .17, 1], (len(motors), 1)), atol=1e-6)

    def test_all_pockets_support_the_stone(self):
        d = self.data
        self.assertEqual(board_cells(self.model), CELLS)
        stone = self.model.geom("stone")
        self.assertEqual(stone.type.item(), mujoco.mjtGeom.mjGEOM_BOX)
        np.testing.assert_allclose(stone.size, [.006, .006, .006])
        for name in CELLS:
            with self.subTest(cell=name):
                target = d.site(name).xpos.copy()
                d.joint("stone_free").qpos[:] = [*target[:2], .025, 1, 0, 0, 0]
                d.joint("stone_free").qvel[:] = 0
                mujoco.mj_step(self.model, d, nstep=250)
                np.testing.assert_allclose(d.body("stone").xpos, target, atol=.0003)

    def test_fingertips_lift_the_stone_from_supply(self):
        m, d = self.model, self.data
        pick = d.body("stone").xpos.copy()
        planner = Placer(m, d)
        high = planner.pose(pick[:2], pick[2] + .038)
        low = planner.pose(pick[:2], pick[2] + planner.pick_tip_height)
        indices = [m.actuator("follower_" + name).id for name in
                   ("shoulder_pan", "shoulder_lift", "elbow_flex",
                    "wrist_flex", "wrist_roll", "gripper")]
        approach = [*high, .26]
        for i, angle in zip(indices, approach):
            joint_id = m.actuator_trnid[i, 0]
            d.qpos[m.jnt_qposadr[joint_id]] = angle
        d.ctrl[indices] = approach
        for goal, steps in [(approach, 250), ([*low, .26], 500),
                            ([*low, -.08], 350), ([*high, -.08], 500)]:
            start = d.ctrl[indices].copy()
            for step in range(steps):
                d.ctrl[indices] = start + (goal - start) * min(1, (step+1) / (.8*steps))
                mujoco.mj_step(m, d)
        self.assertGreater(d.body("stone").xpos[2], .015)
        contacts = set()
        stone_id = m.geom("stone").id
        for c in d.contact:
            if stone_id in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == stone_id else c.geom1
                contacts.add(m.body(m.geom_bodyid[other]).name)
        self.assertEqual(contacts, {"follower_gripper", "follower_jaw"})


if __name__ == "__main__":
    unittest.main()
