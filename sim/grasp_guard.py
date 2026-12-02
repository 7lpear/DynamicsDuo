"""MuJoCo adapter for the shared telemetry-based grasp detector."""

from .control import CHANNELS
from .grasp_monitor import GraspMonitor


class GraspGuard(GraspMonitor):
    def __init__(self, model, data, mode):
        self.model, self.data = model, data
        self.qaddr = [model.joint("follower_" + n).qposadr[0] for n in CHANNELS]
        self.gripper_velocity = model.joint("follower_gripper").dofadr[0]
        self.motors = [model.actuator("follower_" + n).id for n in CHANNELS]
        motor = self.motors[-1]
        self.target_min, self.target_max = model.actuator_ctrlrange[motor]
        super().__init__(data.qpos[self.qaddr[-1]], mode)

    def gripper_target(self, command):
        return float(min(self.target_max, max(self.target_min, command)))

    def before_action(self, action):
        self.before_command(self.data.time, self.data.qpos[self.qaddr[-1]], self.gripper_target(action[-1]))

    def observe(self):
        self.observe_sample(
            self.data.time, self.data.qpos[self.qaddr[-1]],
            self.data.qvel[self.gripper_velocity],
            self.gripper_target(self.data.ctrl[self.motors[-1]]),
        )

    def finish(self, budget_exhausted):
        report = super().finish(budget_exhausted)
        if self.stopped:
            # Simulated position hold; this is not a hardware emergency stop.
            self.data.ctrl[self.motors] = self.data.qpos[self.qaddr]
        return report
