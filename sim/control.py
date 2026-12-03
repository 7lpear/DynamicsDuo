"""Run a 30 Hz position policy on the workcell's 2 ms physics clock."""

import mujoco
import numpy as np

from .placement import JOINTS, Placer
from .scoring import PlacementJudge


FPS = 30
CHANNELS = (*JOINTS, "gripper")


class SampledTeacher(Placer):
    """Reuse the game's IK and feedback decisions, yielding command endpoints."""

    def __init__(self, model, data):
        super().__init__(model, data)
        self.planned_steps = 0

    def move(self, joints, opening, steps):
        ticks_per_step = self.model.opt.timestep * FPS
        first = round(self.planned_steps * ticks_per_step)
        self.planned_steps += steps
        count = round(self.planned_steps * ticks_per_step) - first
        start = self.data.ctrl[self.motors].copy()
        goal = np.r_[joints, opening]
        for tick in range(1, count + 1):
            yield start + (goal - start) * min(1., tick / (.8 * count))


class RecoveryTeacher(SampledTeacher):
    """Open a missed grasp, retreat vertically, then re-localize and pick up."""

    def motion_frames(self, target, stone):
        current = self.data.qpos[self.qaddr].copy()
        self.seed = current.copy()
        yield from self.move(current, .35, 200)
        gripper = self.data.body("follower_gripper")
        tip = gripper.xpos + gripper.xmat.reshape(3, 3) @ np.array([0., 0., -.098])
        yield from self.move(self.pose(tip[:2], max(.045, tip[2] + .025)), .35, 350)
        # The normal teacher reads the cube position again after this retreat.
        return (yield from super().motion_frames(target, stone))


def action_frames(model, data, target, occupied, actions, on_sample=None, criterion="precise", stone="stone"):
    """Observe before acting, interpolate, then measure the resulting physics."""
    motors = [model.actuator("follower_" + name).id for name in CHANNELS]
    qaddr = [model.joint("follower_" + name).qposadr[0] for name in CHANNELS]
    judge = PlacementJudge(model, data, criterion=criterion)
    lifted = False
    previous_step = 0
    for tick, action in enumerate(actions):
        if on_sample is not None:
            on_sample(tick, data.time, data.qpos[qaddr], action)
        end_step = round((tick + 1) / (FPS * model.opt.timestep))
        steps = end_step - previous_step
        start = data.ctrl[motors].copy()
        change = action - start
        for step in range(1, steps + 1):
            data.ctrl[motors] = start + change * (step / steps)
            mujoco.mj_step(model, data)
        previous_step = end_step
        mujoco.mj_forward(model, data)
        lifted = lifted or judge.is_lifted(stone)
        yield data.time
    return judge.result(target, occupied, stone, lifted)


def finish_frames(frames, after_tick=None):
    while True:
        try:
            timestamp = next(frames)
        except StopIteration as done:
            return done.value
        if after_tick is not None:
            after_tick(timestamp)


def run_actions(model, data, target, occupied, actions, on_sample=None, after_tick=None, criterion="precise"):
    frames = action_frames(model, data, target, occupied, actions, on_sample, criterion)
    return finish_frames(frames, after_tick)
