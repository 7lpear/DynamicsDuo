"""Physical placement checks shared by controllers and action-only replay."""

import numpy as np

from .game import CELLS


class PlacementJudge:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.centers = np.array([data.site(cell).xpos.copy() for cell in CELLS])
        self.fingers = {model.body("follower_gripper").id, model.body("follower_jaw").id}
        self.floor = model.geom("pocket_floor").id

    def contacts(self, stone):
        geom = self.model.geom(stone).id
        others = set()
        for contact in self.data.contact:
            a, b = contact.geom1, contact.geom2
            if a == geom or b == geom:
                others.add(b if a == geom else a)
        return others

    def finger_contacts(self, stone):
        return self.fingers.intersection(self.model.geom_bodyid[g] for g in self.contacts(stone))

    def is_lifted(self, stone):
        return self.data.geom(stone).xpos[2] > .021 and self.finger_contacts(stone) == self.fingers

    def measure(self, stone):
        info = self.seating_details(stone)
        settled = (info["floor_contact"] and info["nearest_error_mm"] < 2.0 and
                   abs(info["height_error_mm"]) < .5 and info["linear_speed_m_s"] < .001 and
                   info["angular_speed_rad_s"] < .05)
        return info["nearest"] if settled else None

    def seating_details(self, stone):
        """Report the physical checks for the nearest recess after withdrawal."""
        center = self.data.geom(stone).xpos
        distances = np.linalg.norm(self.centers[:, :2] - center[:2], axis=1)
        index = int(np.argmin(distances))
        rest_z = self.centers[index, 2] + self.model.geom(stone).size[2]
        velocity = self.data.joint(stone + "_free").qvel
        return {"nearest": CELLS[index], "nearest_error_mm": float(1000 * distances[index]),
                "height_error_mm": float(1000 * (center[2] - rest_z)),
                "floor_contact": self.floor in self.contacts(stone),
                "linear_speed_m_s": float(np.linalg.norm(velocity[:3])),
                "angular_speed_rad_s": float(np.linalg.norm(velocity[3:]))}

    def result(self, target, occupied, stone, lifted):
        actual = self.measure(stone)
        released = not self.finger_contacts(stone)
        disturbed = [cell for cell in occupied if self.measure("at_" + cell) != cell]
        if not lifted:
            status = "grasp_failed"
        elif actual != target or not released:
            status = "placement_failed"
        elif disturbed:
            status = "previous_stone_displaced"
        else:
            status = "placed"
        error = np.linalg.norm(self.data.geom(stone).xpos[:2] - self.data.site(target).xpos[:2])
        return dict(target=target, observed=actual, success=status == "placed", status=status,
                    lifted=bool(lifted), released=released, error_mm=round(1000 * float(error), 3),
                    displaced=disturbed)
