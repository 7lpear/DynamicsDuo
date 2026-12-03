"""Physical placement checks shared by controllers and action-only replay."""

import mujoco
import numpy as np

from .scene import board_cells


class PlacementJudge:
    def __init__(self, model, data, criterion="precise"):
        if criterion not in ("precise", "target_cell"):
            raise ValueError(f"Unknown placement criterion: {criterion}")
        self.criterion = criterion
        self.model = model
        self.data = data
        self.cells = board_cells(model)
        self.centers = np.array([data.site(cell).xpos.copy() for cell in self.cells])
        self.half_cell = np.array([np.diff(np.unique(self.centers[:, axis])).min() / 2 for axis in (0, 1)])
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
        position_ok = (info["within_cell"] if self.criterion == "target_cell" else
                       info["nearest_error_mm"] < 2.0 and abs(info["height_error_mm"]) < .5)
        settled = (info["floor_contact"] and position_ok and info["linear_speed_m_s"] < .001 and
                   info["angular_speed_rad_s"] < .05)
        return info["nearest"] if settled else None

    def seating_details(self, stone):
        """Report the physical checks for the nearest recess after withdrawal."""
        center = self.data.geom(stone).xpos
        distances = np.linalg.norm(self.centers[:, :2] - center[:2], axis=1)
        index = int(np.argmin(distances))
        # The entire projected cube must fit between the midpoints to adjacent cells.
        geom = self.model.geom(stone)
        rotation = self.data.geom(stone).xmat.reshape(3, 3)
        if geom.type.item() == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = geom.dataid.item()
            start = self.model.mesh_vertadr[mesh]
            vertices = self.model.mesh_vert[start:start + self.model.mesh_vertnum[mesh]]
            projected = vertices @ rotation[:2].T + (center[:2] - self.centers[index, :2])
            within_cell = bool(np.all(np.abs(projected) <= self.half_cell))
        else:
            half_extent = np.abs(rotation) @ geom.size
            within_cell = bool(np.all(np.abs(center[:2] - self.centers[index, :2]) +
                                      half_extent[:2] <= self.half_cell))
        # The free body origin is on the stone's bottom face in both scene formats.
        rest_z = self.centers[index, 2] + geom.pos[2]
        velocity = self.data.joint(stone + "_free").qvel
        return {"nearest": self.cells[index], "nearest_error_mm": float(1000 * distances[index]),
                "height_error_mm": float(1000 * (center[2] - rest_z)),
                "within_cell": within_cell,
                "floor_contact": self.floor in self.contacts(stone),
                "linear_speed_m_s": float(np.linalg.norm(velocity[:3])),
                "angular_speed_rad_s": float(np.linalg.norm(velocity[3:]))}

    def result(self, target, occupied, stone, lifted):
        actual = self.measure(stone)
        released = not self.finger_contacts(stone)
        disturbed = [cell for cell in occupied if self.measure("at_" + cell) != cell]
        if not lifted and self.criterion == "precise":
            status = "grasp_failed"
        elif actual != target or not released:
            status = "placement_failed" if lifted else "grasp_failed"
        elif disturbed:
            status = "previous_stone_displaced"
        else:
            status = "placed"
        error = np.linalg.norm(self.data.geom(stone).xpos[:2] - self.data.site(target).xpos[:2])
        return dict(target=target, observed=actual, success=status == "placed", status=status,
                    lifted=bool(lifted), released=released, error_mm=round(1000 * float(error), 3),
                    displaced=disturbed)
