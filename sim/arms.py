"""Build the follower's MJCF bodies from its SO-101 URDF. Coordinates are metres."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


MODEL_DIR = Path(__file__).resolve().parent / "assets" / "so101"
NAMES = dict(Rotation="shoulder_pan", Pitch="shoulder_lift", Elbow="elbow_flex",
             Wrist_Pitch="wrist_flex", Wrist_Roll="wrist_roll", Jaw="gripper")
FINGER_SECTIONS = {
    "wrist_roll_follower_so101_v1.stl": (2, [.045, .075, .092]),
    "moving_jaw_so101_v1.stl": (1, [-.070, -.052, -.025]),
}


def numbers(values):
    return " ".join(f"{v:.9g}" for v in values)


def pose(element):
    origin = element.find("origin")
    return dict(pos=origin.get("xyz"), euler=origin.get("rpy"))


def finger_colliders(assets, body, path, transform, axis, cuts):
    """Slice a finger CAD mesh into convex pieces, preserving the jaw opening."""
    stl = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("attr", "<u2")])
    faces = np.frombuffer(path.read_bytes(), stl, offset=84)["points"]
    vertices = faces.reshape(-1, 3)
    a, b = vertices, np.roll(faces, -1, axis=1).reshape(-1, 3)
    sections = [np.empty((0, 3))]
    for cut in cuts:
        crossing = (a[:, axis] < cut) != (b[:, axis] < cut)
        start, delta = a[crossing], b[crossing] - a[crossing]
        ratio = (cut - start[:, axis]) / delta[:, axis]
        sections.append(start + ratio[:, None] * delta)
    sections.append(np.empty((0, 3)))
    bounds = [-np.inf, *cuts, np.inf]
    for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        inside = vertices[(vertices[:, axis] >= lo) & (vertices[:, axis] <= hi)]
        cloud = np.unique(np.round(np.vstack([inside, *sections[i:i+2]]), 7), axis=0)
        name = f"{path.stem}_part{i}"
        ET.SubElement(assets, "mesh", name=name, vertex=numbers(cloud.ravel()))
        ET.SubElement(body, "geom", type="mesh", mesh=name, **transform, group="3",
                      contype="2", conaffinity="1", rgba="0 0 0 0", friction="1 .004 .0001")


def add_follower(world, assets, actuators, base_mm, yaw_deg, plastic_rgba=(.92, .92, .90, 1)):
    robot = ET.parse(MODEL_DIR / "urdf/so101_new_calib.urdf").getroot()
    links = {link.get("name"): link for link in robot.findall("link")}
    joints = robot.findall("joint")
    root, = set(links) - {j.find("child").get("link") for j in joints}
    bodies = {}

    def build(parent, name, transform, joint=None):
        link = links[name]
        body = ET.SubElement(parent, "body", name=f"follower_{name}", **transform)
        bodies[name] = body
        if joint is not None and joint.get("type") == "revolute":
            key = joint.get("name")
            key = f"follower_{NAMES.get(key, key)}"
            limit = joint.find("limit")
            limits = f"{limit.get('lower')} {limit.get('upper')}"
            ET.SubElement(body, "joint", name=key, axis=joint.find("axis").get("xyz"),
                          range=limits, damping="0.16", armature="0.002")
            finger = key.endswith("_gripper")
            ET.SubElement(actuators, "position", name=key, joint=key,
                          kp="6" if finger else "30", kv=".2" if finger else "1",
                          ctrlrange=limits, forcerange="-.4 .4" if finger else "-2 2")
        inertia = link.find("inertial")
        if inertia is not None and float(inertia.find("mass").get("value")) > 0:
            tensor = inertia.find("inertia")
            ET.SubElement(body, "inertial", pos=inertia.find("origin").get("xyz"),
                          mass=inertia.find("mass").get("value"),
                          fullinertia=" ".join(tensor.get(k) for k in
                                               ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        for visual in link.findall("visual"):
            mesh = Path(visual.find("geometry/mesh").get("filename")).name
            path = MODEL_DIR / "meshes" / mesh
            if assets.find(f"mesh[@name='{mesh}']") is None:
                ET.SubElement(assets, "mesh", name=mesh, file=str(path))
            # The source URDF uses the same meshes for collision and appearance.
            motor = mesh.startswith("sts3215")
            geom = ET.SubElement(body, "geom", type="mesh", mesh=mesh, **pose(visual),
                                 rgba=".16 .16 .17 1" if motor else numbers(plastic_rgba),
                                 contype="2", conaffinity="1", friction="1 0.004 0.0001")
            if mesh in FINGER_SECTIONS:
                geom.set("contype", "0")
                geom.set("conaffinity", "0")
                finger_colliders(assets, body, path, pose(visual), *FINGER_SECTIONS[mesh])
        for child in joints:
            if child.find("parent").get("link") == name:
                build(body, child.find("child").get("link"), pose(child), child)

    build(world, root, dict(pos=numbers(np.asarray(base_mm) / 1000),
                            euler=numbers([0, 0, np.radians(yaw_deg)])))
    return bodies
