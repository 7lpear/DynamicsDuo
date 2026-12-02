"""Check the default workcell without opening a window or connecting hardware."""

import unittest

import mujoco
import numpy as np

from .scene import CAMERAS, load_scene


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
        self.assertEqual(self.model.nsite, 64)
        stone = self.model.geom("stone")
        self.assertEqual(stone.type.item(), mujoco.mjtGeom.mjGEOM_BOX)
        np.testing.assert_allclose(stone.size, [.006, .006, .006])
        for col in "ABCDEFGH":
            for row in range(1, 9):
                name = f"{col}{row}"
                with self.subTest(cell=name):
                    target = d.site(name).xpos.copy()
                    d.joint("stone_free").qpos[:] = [*target[:2], .025, 1, 0, 0, 0]
                    d.joint("stone_free").qvel[:] = 0
                    mujoco.mj_step(self.model, d, nstep=250)
                    np.testing.assert_allclose(d.body("stone").xpos, target, atol=.0003)

    def test_fingertips_lift_the_stone_from_supply(self):
        # Joint targets (rad) for this fixture. Only the initial approach pose
        # is set directly. The actuators lower, close and lift under gravity.
        high = [-.55888274, .05345073, .41205740, .61035899, 1.57079830]
        low = [-.55888298, .17634598, .48642723, .41309392, 1.57079830]
        m, d = self.model, self.data
        indices = [m.actuator("follower_" + name).id for name in
                   ("shoulder_pan", "shoulder_lift", "elbow_flex",
                    "wrist_flex", "wrist_roll", "gripper")]
        approach = [*high, .35]
        for i, angle in zip(indices, approach):
            joint_id = m.actuator_trnid[i, 0]
            d.qpos[m.jnt_qposadr[joint_id]] = angle
        d.ctrl[indices] = approach
        for goal, steps in [(approach, 250), ([*low, .35], 500),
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
