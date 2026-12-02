"""SO-101 tabletop scene. All layout and mount offsets in layout.json use mm."""

import io
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image

from .arms import add_follower, numbers


DEFAULT_LAYOUT = Path(__file__).with_name("layout.json")
CAMERAS = ("camera1", "camera3")
BOARD_SITE_GROUP = 4


def board_cells(model):
    """Return the playable sites in the model's row-major order."""
    return tuple(model.site(i).name for i in range(model.nsite)
                 if model.site_group[i] == BOARD_SITE_GROUP)


def metres(values):
    return np.asarray(values, dtype=float) / 1000


def add_board(world, assets, board):
    width, thickness, pitch, diameter, depth = metres([
        board[k] for k in ("width_mm", "thickness_mm", "pitch_mm",
                           "pocket_diameter_mm", "pocket_depth_mm")])
    count = board["count"]
    if not (0 < depth < thickness and 0 < diameter < pitch
            and (count - 1) * pitch + diameter < width):
        raise ValueError("Pockets must fit within the plate, below its top and above its base.")
    centers = (np.arange(count) - (count - 1) / 2) * pitch
    # Smooth printed appearance. Separate convex rims keep contact with the
    # flat pocket floor stable even for a small, flat-bottomed stone.
    coords = np.linspace(-width / 2, width / 2, 513)
    delta = abs(coords[:, None] - centers).min(axis=1)
    radius = np.hypot(delta, delta[:, None])
    bevel = width / (len(coords) - 1)
    elevation = np.clip((radius - diameter / 2 + bevel) / bevel, 0, 1)
    image = io.BytesIO()
    Image.fromarray(np.uint8(255 * elevation)).save(image, format="PNG")
    ET.SubElement(assets, "hfield", name="pockets", file="pockets.png",
                  size=numbers([width / 2, width / 2, depth, thickness - depth]))
    # The native viewer reports the selected body and its local hit point.
    # Give the visible board its own fixed frame, separate from the tabletop.
    board_body = ET.SubElement(world, "body", name="gomoku_board")
    ET.SubElement(board_body, "geom", type="hfield", hfield="pockets", name="board",
                  pos=numbers([0, 0, thickness-depth]), rgba="0.90 0.89 0.85 1",
                  contype="0", conaffinity="0")
    floor = thickness - depth
    hidden = dict(group="3", rgba="0 0 0 0")
    ET.SubElement(world, "geom", type="box", name="pocket_floor", **hidden,
                  pos=numbers([0, 0, floor/2]), size=numbers([width/2, width/2, floor/2]))
    angle = np.arange(17) * np.pi / 8
    directions = np.column_stack([np.cos(angle), np.sin(angle)])
    inner = directions * diameter / 2
    outer = directions * (pitch / 2 / abs(directions).max(axis=1))[:, None]
    for i in range(16):
        quad = [inner[i], outer[i], outer[i+1], inner[i+1]]
        vertices = [[*point, z] for z in (0, depth) for point in quad]
        ET.SubElement(assets, "mesh", name=f"rim_{i}", vertex=numbers(np.ravel(vertices)))
    gap = (width - count * pitch) / 2
    if gap < -1e-9:
        raise ValueError("The pocket tiles exceed the outer board width.")
    if gap > 1e-9:
        for sign in (-1, 1):
            center = sign * (width-gap) / 2
            box(world, [center, 0, floor+depth/2], [gap/2, width/2, depth/2],
                hidden["rgba"], group="3")
            box(world, [0, center, floor+depth/2], [count*pitch/2, gap/2, depth/2],
                hidden["rgba"], group="3")
    # A1 is the upper-left recess in the C920 image, as in gomoku_robot.
    for row, y in enumerate(centers, start=1):
        for col, x in enumerate(reversed(centers)):
            for i in range(16):
                ET.SubElement(world, "geom", type="mesh", mesh=f"rim_{i}",
                              pos=numbers([x, y, floor]), **hidden)
            ET.SubElement(world, "site", name=f"{chr(65+col)}{row}",
                          pos=numbers([x, y, thickness-depth]), size=".001",
                          group=str(BOARD_SITE_GROUP))
    return image.getvalue()


def box(parent, pos, halfsize, rgba, **kwargs):
    return ET.SubElement(parent, "geom", type="box", pos=numbers(pos),
                         size=numbers(halfsize), rgba=rgba, **kwargs)


DARK = ".10 .10 .11 1"
CUBE_RGBA = {"black": (.07, .07, .075, 1), "white": (.98, .98, .98, 1)}


def strut(parent, start, end, radius):
    ET.SubElement(parent, "geom", type="capsule", fromto=numbers([*start, *end]),
                  size=str(radius), rgba=DARK)


def add_camera(parent, cfg, housing):
    lens, target = metres(cfg["lens_mm"]), metres(cfg["target_mm"])
    back = lens - target
    back /= np.linalg.norm(back)
    up = np.cross(back, cfg["image_right"])
    up /= np.linalg.norm(up)
    right = np.cross(up, back)
    mount = ET.SubElement(parent, "body", name=cfg["camera"] + "_mount",
                          pos=numbers(lens), xyaxes=numbers([*right, *up]))
    ET.SubElement(mount, "camera", name=cfg["camera"], fovy=str(cfg["fovy_deg"]))
    box(mount, [0, 0, .016], housing, DARK)
    ET.SubElement(mount, "geom", type="cylinder", pos="0 0 .0065", size=".008 .006",
                  rgba="0.035 0.035 0.04 1")


def add_rig(world, cfg):
    post, boom = cfg["post"], cfg["boom"]
    base, lens = metres(post["base_mm"]), metres(post["lens_mm"])
    height = lens[2] + .021
    box(world, base + [0, 0, .003], [.022, .030, .003], DARK)
    box(world, base + [0, 0, height/2], [.013, .013, height/2], DARK)
    strut(world, base + [0, 0, height], lens + [.003, 0, .014], .006)
    base, elbow, lens = map(metres, [boom["base_mm"], boom["elbow_mm"], boom["lens_mm"]])
    box(world, base + [0, 0, -.014], [.016, .014, .027], DARK)
    for offset in (np.array([0, -.010, 0]), np.array([0, .010, 0])):
        strut(world, base + offset, elbow + offset, .005)
        strut(world, elbow + offset, lens + offset + [0, 0, .03], .005)
    add_camera(world, boom, [.045, .015, .012])
    add_camera(world, post, [.015, .015, .002])


def load_scene(layout=DEFAULT_LAYOUT, *, occupied=None, stone_color="black",
               reserve_cubes=False):
    cfg = json.loads(layout.read_text(encoding="utf-8"))
    count = cfg["board"]["count"]
    root = ET.Element("mujoco", model=f"SO-101 {count}x{count} board")
    ET.SubElement(root, "compiler", angle="radian", eulerseq="XYZ")
    option = ET.SubElement(root, "option", timestep=".002", integrator="implicitfast",
                           cone="elliptic")
    ET.SubElement(option, "flag", multiccd="enable")
    ET.SubElement(root, "statistic", center="-.04 -.08 .13", extent=".68")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="960", offheight="720", azimuth="95",
                  elevation="-29")
    ET.SubElement(visual, "map", znear=".005")
    ET.SubElement(visual, "headlight", ambient=".38 .38 .38", diffuse=".27 .27 .27",
                  specular=".02 .02 .02")
    assets = ET.SubElement(root, "asset")
    ET.SubElement(assets, "texture", type="skybox", builtin="gradient", width="64",
                  height="384", rgb1=".77 .80 .82", rgb2=".54 .56 .56")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="-.3 -.3 1.3", dir=".15 .1 -1",
                  diffuse=".35 .35 .35", ambient=".04 .04 .04", castshadow="false")
    ET.SubElement(world, "light", pos=".5 .4 1", dir="-.25 -.15 -1", castshadow="false",
                  diffuse=".18 .18 .18")
    box(world, [.6, 0, .55], [.013, 1.5, 1.3], ".81 .81 .79 1")
    box(world, [0, 0, -.76], [2, 2, .01], ".47 .46 .44 1")
    box(world, [.35, -.14, .012], [.08, .12, .012], DARK)
    box(world, [.39, -.14, .09], [.012, .022, .075], DARK)
    box(world, [.39, -.14, .32], [.012, .25, .15], DARK)
    box(world, [.147, 0, -.014], [.395, .72, .014], ".86 .86 .84 1", name="table")
    actuator = ET.SubElement(root, "actuator")
    arm = cfg["follower"]
    bodies = add_follower(world, assets, actuator, arm["base_mm"], arm["yaw_deg"],
                          arm.get("plastic_rgba", (.92, .92, .90, 1)))
    y = arm["base_mm"][1] / 1000
    box(world, [-.256, y, -.017], [.008, .017, .036], DARK)
    box(world, [-.241, y, -.048], [.020, .017, .005], DARK)
    if cfg.get("wrist"):
        lens = metres(cfg["wrist"]["lens_mm"])
        strut(bodies["gripper"], [-.012, -.019, -.020], lens + [0, 0, .015], .004)
        add_camera(bodies["gripper"], cfg["wrist"], [.015, .015, .002])
    add_rig(world, cfg)
    heightmap = add_board(world, assets, cfg["board"])
    half_edge = cfg["stone"].get("edge_mm", 12) / 2000
    xy = metres(cfg["stone"]["supply_xy_mm"])
    def cube(name, position, color, parked=False):
        body = ET.SubElement(world, "body", name=name, pos=numbers(position),
                             gravcomp="1" if parked else "0")
        ET.SubElement(body, "freejoint", name=name + "_free")
        rgba = "0 0 0 0" if parked else numbers(CUBE_RGBA[color])
        box(body, [0, 0, half_edge], [half_edge] * 3, rgba, name=name,
            mass=str(cfg["stone"]["mass_g"] / 1000), friction=".85 .003 .0001", condim="4",
            priority="1", solref=".006 1", solimp=".98 .995 .0002")

    sites = {s.get("name"): s.get("pos").split() for s in world.findall("site")}
    if reserve_cubes:
        # Each cell has a free cube. Unused ones wait below the table without
        # gravity or contact until a human or the robot introduces them.
        ET.SubElement(world, "site", name="cube_supply", pos=numbers([*xy, .0001]),
                      size=".001", rgba="0 0 0 0")
        for cell, xyz in sites.items():
            cube("at_" + cell, [*map(float, xyz[:2]), -.4], "black", parked=True)
    else:
        cube("stone", [*xy, .0001], stone_color)
        for cell, color in (occupied or {}).items():
            cube("at_" + cell, np.asarray(sites[cell], dtype=float), color)
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="workcell_home")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"),
                                           {"pockets.png": heightmap})
    data = mujoco.MjData(model)
    for joint, deg in zip(("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
                           "wrist_roll", "gripper"), arm["home_deg"], strict=True):
        name = f"follower_{joint}"
        data.joint(name).qpos[:] = np.radians(deg)
        data.ctrl[model.actuator(name).id] = np.radians(deg)
    model.key_qpos[0] = data.qpos
    model.key_ctrl[0] = data.ctrl
    mujoco.mj_forward(model, data)
    return model, data
