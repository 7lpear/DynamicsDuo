"""Feedback controller and post-release measurement for the simulated SO-101."""

import mujoco
import numpy as np

from .scoring import PlacementJudge

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
OPEN, CLOSED, RELEASE = .35, -.08, .10


class Placer:
    def __init__(self, model, data, on_frame=None):
        self.model, self.data = model, data
        names = ["follower_" + joint for joint in JOINTS]
        joints = [model.joint(name).id for name in names]
        self.qaddr = model.jnt_qposadr[joints]
        self.limits = model.jnt_range[joints].T
        self.motors = [model.actuator(name).id for name in [*names, "follower_gripper"]]
        self.ik = mujoco.MjData(model)
        self.marked_supply = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "supply_area") >= 0
        self.stocked_supply = self.marked_supply or (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "supply_tray") >= 0
        )
        self.pick_tip_height = .008 if self.stocked_supply else .006
        for name in ("supply_pick_tip_height", "tray_pick_tip_height"):
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_NUMERIC, name) >= 0:
                self.pick_tip_height = model.numeric(name).data.item()
                break
        self.seed = np.radians([-32, 8, 55, -22, 90])
        self.on_frame = on_frame
        self.judge = PlacementJudge(model, data)

    def pose(self, xy, z):
        target = np.array([*xy, z])

        def residual(q):
            self.ik.qpos[self.qaddr] = q
            mujoco.mj_kinematics(self.model, self.ik)
            gripper = self.ik.body("follower_gripper")
            rotation = gripper.xmat.reshape(3, 3)
            tip = gripper.xpos + rotation @ [0, 0, -.098]
            return np.r_[80 * (tip - target), rotation[2, 2] - .88, rotation[2, 0]]

        q = self.seed.copy()
        axes = np.eye(len(q))
        for _ in range(100):
            error = residual(q)
            if np.linalg.norm(error) < 1e-6:
                break
            jac = np.column_stack([(residual(q + axis * 1e-5) - error) / 1e-5
                                   for axis in axes])
            update = np.linalg.solve(jac.T @ jac + .0001 * axes, -jac.T @ error)
            update /= max(1., abs(update).max() / .2)
            for scale in (1., .5, .25, .125, .0625):
                new = np.clip(q + scale * update, *self.limits)
                if np.linalg.norm(residual(new)) < np.linalg.norm(error):
                    break
            else:
                break
            q = new
        self.seed = q
        return q

    def move(self, joints, opening, steps):
        goal = np.r_[joints, opening]
        start = self.data.ctrl[self.motors].copy()
        for i in range(steps):
            self.data.ctrl[self.motors] = start + (goal-start) * min(1, (i+1)/(.8*steps))
            mujoco.mj_step(self.model, self.data)
            if (i + 1) % 16 == 0:
                yield self.data.time

    def place(self, target, occupied=()):
        frames = self.placement_frames(target, occupied)
        while True:
            try:
                next(frames)
            except StopIteration as done:
                return done.value
            if self.on_frame:
                self.on_frame()

    def placement_frames(self, target, occupied=(), stone="stone"):
        lifted = yield from self.motion_frames(target, stone)
        mujoco.mj_forward(self.model, self.data)
        return self.judge.result(target, occupied, stone, lifted)

    def motion_frames(self, target, stone):
        d = self.data
        goal = d.site(target).xpos.copy()
        xy = d.body(stone).xpos[:2].copy()
        support_z = d.body(stone).xpos[2]
        high = self.pose(xy, support_z + (.038 if self.stocked_supply else .034))
        low = self.pose(xy, support_z + self.pick_tip_height)
        pickup_open = .26 if self.stocked_supply else OPEN
        yield from self.move(high, pickup_open, 500)
        yield from self.move(low, pickup_open, 500)
        yield from self.move(low, CLOSED, 350)
        yield from self.move(high, CLOSED, 500)
        lifted = self.judge.is_lifted(stone)
        if lifted:
            # Finish the lateral transfer above the board, then lower enough to
            # drop the cube vertically while keeping the jaw above its neighbors.
            release_height = .024 if self.stocked_supply else .029
            cube = d.geom(stone)
            half_size = self.model.geom(stone).size
            for height in (.050, .050, .035, release_height):
                z = height
                for correction in range(5):
                    if self.marked_supply and height == release_height and correction >= 2:
                        # Align at the nominal height before using the tilted cube's lowest corner.
                        half_height = np.abs(cube.xmat.reshape(3, 3)[2]) @ half_size
                        clearance = cube.xpos[2] - half_height - goal[2]
                        z = np.clip(z + .8 * (.0015 - clearance), .019, .026)
                    delta = goal[:2] - cube.xpos[:2]
                    xy += delta * min(.8, .035 / max(.001, np.linalg.norm(delta)))
                    yield from self.move(self.pose(xy, z), CLOSED, 125)
            # Release with a small opening so the jaw clears adjacent cubes.
            yield from self.move(self.seed, RELEASE, 220)
            yield from self.move(self.pose(xy, .065), RELEASE, 450)
        # Withdraw so that the board camera can see the result.
        yield from self.move(np.radians([48, -75, 80, 0, 20]), OPEN, 500)
        return lifted
