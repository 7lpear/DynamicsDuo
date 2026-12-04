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

    def test_front_and_left_views_relative_to_the_arm(self):
        m, d = self.model, self.data
        board = d.body("gomoku_board").xpos
        front = board[:2] - d.body("follower_base").xpos[:2]
        front /= np.linalg.norm(front)
        left = np.array([-front[1], front[0]])
        directions = []
        for camera, side in (("camera3", front), ("camera1", left)):
            cam = d.cam(camera)
            offset = cam.xpos[:2] - board[:2]
            self.assertGreater(offset @ side / np.linalg.norm(offset), .95)
            forward = -cam.xmat.reshape(3, 3)[:, 2]
            self.assertLess(forward[2], 0)
            heading = forward[:2] / np.linalg.norm(forward[:2])
            self.assertLess(heading @ side, -.95)
            directions.append(heading)
        self.assertLess(abs(directions[0] @ directions[1]), .10)

        # The front image also includes the arm's joints in its parked pose.
        arm = np.array([d.body("follower_" + link).xpos for link in
                        ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "jaw")])
        cam = d.cam("camera3")
        local = (arm - cam.xpos) @ cam.xmat.reshape(3, 3)
        half_height = -local[:, 2] * np.tan(np.deg2rad(m.cam("camera3").fovy.item() / 2))
        self.assertTrue(np.all(abs(local[:, 0]) < half_height * 4 / 3))
        self.assertTrue(np.all(abs(local[:, 1]) < half_height))

    def test_white_workcell_with_two_c920e_cameras(self):
        m = self.model
        surfaces = [m.geom("table"), m.geom("board"), m.geom("stone_print")]
        surfaces.extend(m.geom(f"table_leg_{i}_{j}") for i, j in product(range(2), repeat=2))
        for n in range(1, 6):
            np.testing.assert_allclose(m.geom(f"stock_black_{n}_print").rgba, [.07, .07, .075, 1])
        for name in CAMERAS:
            stand = m.body(name + "_stand")
            surfaces.append(m.geom(stand.geomadr.item()))
            mount = m.body(name + "_mount")
            np.testing.assert_allclose(mount.pos, [.0542, 0, .243])
            np.testing.assert_allclose(m.geom(mount.geomadr.item()).size, [.047, .014, .013])
            self.assertAlmostEqual(m.cam(name).fovy.item(), 43.3)
        for geom in surfaces:
            rgb = geom.rgba[:3]
            self.assertGreaterEqual(rgb.min(), .8)
            np.testing.assert_allclose(rgb, rgb[0])

    def test_table_dimensions_and_supported_fixtures(self):
        m, d = self.model, self.data
        top = m.geom("table").size
        center = d.geom("table").xpos
        np.testing.assert_allclose(2 * top, [.600, .400, .020])
        np.testing.assert_allclose(m.geom("table").rgba, [.84, .84, .84, 1])
        surface = center[2] + top[2]
        ground = d.geom("floor").xpos[2] + m.geom("floor").size[2]
        self.assertAlmostEqual(surface, 0.)
        self.assertAlmostEqual(surface - ground, .250)
        for i, j in product(range(2), repeat=2):
            leg = f"table_leg_{i}_{j}"
            z, half = d.geom(leg).xpos[2], m.geom(leg).size[2]
            np.testing.assert_allclose([z-half, z+half], [ground, center[2]-top[2]])
        for body, half_xy in [("gomoku_board", [.075, .075]), ("supply_area", [.009, .009]),
                              ("camera1_stand", [.055, .048]), ("camera3_stand", [.055, .048])]:
            pose = d.body(body)
            with self.subTest(body=body):
                self.assertAlmostEqual(pose.xpos[2], surface)
                reach = np.abs(pose.xmat.reshape(3, 3)[:2, :2]) @ half_xy
                clearance = top[:2] - abs(pose.xpos[:2] - center[:2]) - reach
                self.assertTrue(np.all(clearance >= .005), clearance)

    def test_single_pickup_stone_rests_on_the_table_within_the_outline(self):
        m, d = self.model, self.data
        area = m.body("supply_area")
        edges = np.flatnonzero(m.geom_bodyid == area.id)
        self.assertEqual(len(edges), 4)
        self.assertTrue(np.all(m.geom_contype[edges] == 0))
        self.assertTrue(np.all(m.geom_conaffinity[edges] == 0))
        self.assertEqual(area.mocapid.item(), -1)
        outer = (abs(m.geom_pos[edges, :2]) + m.geom_size[edges, :2]).max(axis=0)
        np.testing.assert_allclose(outer, [.009, .009])
        mujoco.mj_step(m, d, nstep=100)
        table = m.geom("table").id
        geom = m.geom("stone")
        xy = abs(d.geom("stone").xpos[:2] - d.body("supply_area").xpos[:2])
        self.assertTrue(np.all(xy + geom.size[:2] < .0075))
        self.assertTrue(any({c.geom1, c.geom2} == {table, geom.id} for c in d.contact))

    def test_both_cameras_frame_the_board_and_marked_supply(self):
        m, d = self.model, self.data
        stones = [m.body(i).name for i in range(m.nbody)
                  if m.body(i).name == "stone" or m.body(i).name.startswith("stock_")]
        self.assertCountEqual(stones, ["stone", *(f"stock_black_{n}" for n in range(1, 6))])
        points = list(product([-.075, .075], [-.075, .075], [0, .010]))
        area = d.body("supply_area")
        for x, y in product([-.009, .009], repeat=2):
            points.append(area.xpos + area.xmat.reshape(3, 3) @ [x, y, 0])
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
                # Being in frame is insufficient when the parked arm hides a cube.
                visible_groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
                hit = np.empty(1, dtype=np.int32)
                for stone in stones:
                    ray = d.geom(stone).xpos - cam.xpos
                    mujoco.mj_ray(m, d, cam.xpos, ray / np.linalg.norm(ray),
                                  visible_groups, True, -1, hit)
                    self.assertEqual(hit[0], m.geom(stone + "_print").id, (name, stone))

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
