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


def run_actions(model, data, target, occupied, actions, on_sample=None, after_tick=None):
    """Observe before acting, interpolate, then measure the resulting physics."""
    motors = [model.actuator("follower_" + name).id for name in CHANNELS]
    qaddr = [model.joint("follower_" + name).qposadr[0] for name in CHANNELS]
    judge = PlacementJudge(model, data)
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
        lifted = lifted or judge.is_lifted("stone")
        if after_tick is not None:
            after_tick(data.time)
    return judge.result(target, occupied, "stone", lifted)
