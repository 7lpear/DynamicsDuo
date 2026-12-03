"""Grasp detection from telemetry using only the Python standard library."""


class GraspMonitor:
    """Shared detector for live simulation and recorded telemetry."""

    OPEN_POSITION = .15
    CLOSE_TARGET = .02
    VERIFY_TIMEOUT_S = .8
    VERIFY_GAP_RAD = .015
    FULL_CLOSE_TARGET = -.06
    EMPTY_GAP_RAD = .006
    STABLE_TICKS = 3
    GRIPPER_SPEED_RAD_S = .1

    def __init__(self, initial_position, mode="observe"):
        if mode not in ("observe", "stop"):
            raise ValueError(f"Unsupported grasp guard mode: {mode}")
        self.mode = mode
        self.time = 0.
        self.initial_position = float(initial_position)
        self.phase = "approach"
        self.open_seen = bool(self.initial_position >= self.OPEN_POSITION)
        self.started = None
        self.stable = 0
        self.empty_ticks = 0
        self.failure = None
        self.events = []
        self.samples = []

    @property
    def stopped(self):
        return self.mode == "stop" and self.failure is not None

    def event(self, name, **details):
        self.events.append(dict(time_s=self.time, event=name, **details))

    def fail(self, reason):
        if self.failure is None:
            self.failure = reason
            self.phase = "failed"
            self.event(reason)

    def before_command(self, timestamp, position, target):
        """Evaluate the requested gripper target against pre-action feedback."""
        self.time = float(timestamp)
        if self.phase == "approach" and not self.open_seen:
            if position >= self.OPEN_POSITION:
                self.open_seen = True
                self.event("open_confirmed")
        if self.phase == "approach" and self.open_seen and target <= self.CLOSE_TARGET:
            self.started = self.time
            self.phase = "verify_grasp"
            self.event("close_detected")

    def observe_sample(self, timestamp, position, speed, target):
        """Check the encoder gap after executing a command."""
        now = self.time = float(timestamp)
        gap = float(position - target)
        if self.phase == "verify_grasp":
            settled = abs(speed) < self.GRIPPER_SPEED_RAD_S
            closing = target <= self.FULL_CLOSE_TARGET
            blocked = closing and gap >= self.VERIFY_GAP_RAD
            empty = closing and abs(gap) <= self.EMPTY_GAP_RAD
            self.stable = self.stable + 1 if settled and blocked else 0
            self.empty_ticks = self.empty_ticks + 1 if settled and empty else 0
            if self.stable >= self.STABLE_TICKS:
                self.phase = "grasp_inferred"
                self.event("grasp_inferred", position_gap_rad=gap)
            elif now - self.started >= self.VERIFY_TIMEOUT_S:
                if self.empty_ticks >= self.STABLE_TICKS:
                    self.fail("empty_grasp")
                else:
                    self.phase = "inconclusive"
                    self.event("grasp_inconclusive")
        self.samples.append(dict(
            time_s=now, phase=self.phase, gripper_position_rad=float(position),
            gripper_speed_rad_s=float(speed), gripper_target_rad=float(target),
            gripper_gap_rad=gap,
        ))

    def finish(self, budget_exhausted):
        if self.phase == "verify_grasp":
            self.phase = "inconclusive"
            self.event("episode_ended_during_verification")
        elif self.phase == "approach":
            self.event("no_close_detected")
        return dict(mode=self.mode, detector="gripper_motor_feedback", phase=self.phase,
                    failure=self.failure, stopped=self.stopped,
                    initial_gripper_position_rad=self.initial_position,
                    executed_frames=len(self.samples),
                    budget_exhausted=budget_exhausted, events=self.events,
                    thresholds=dict(open_position_rad=self.OPEN_POSITION,
                                    close_target_rad=self.CLOSE_TARGET,
                                    full_close_target_rad=self.FULL_CLOSE_TARGET,
                                    verify_timeout_s=self.VERIFY_TIMEOUT_S,
                                    verify_gap_rad=self.VERIFY_GAP_RAD,
                                    empty_gap_rad=self.EMPTY_GAP_RAD,
                                    stable_ticks=self.STABLE_TICKS,
                                    gripper_speed_rad_s=self.GRIPPER_SPEED_RAD_S))
