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
DEFAULT_WORKCELL = json.loads(DEFAULT_LAYOUT.read_text(encoding="utf-8"))["workcell"]
WORKCELL_ASSETS = Path(__file__).parent / "assets" / "workcell"
CAMERAS = ("camera1", "camera3")
BOARD_SITE_GROUP = 4


def set_play_view(camera):
    """Look across the board from the open side of the desk."""
    camera.lookat[:] = [-.025, -.018, .045]
    camera.distance, camera.azimuth, camera.elevation = .68, 62, -54


def board_cells(model):
    """Return the playable sites in the model's row-major order."""
    return tuple(model.site(i).name for i in range(model.nsite)
                 if model.site_group[i] == BOARD_SITE_GROUP)


def metres(values):
    return np.asarray(values, dtype=float) / 1000


def print_mesh(assets, name, filename, scale=.001):
    ET.SubElement(assets, "mesh", name=name, file=str(WORKCELL_ASSETS / filename),
                  scale=numbers([scale] * 3))


def add_board(world, assets, board):
    width, thickness, pitch, diameter, depth = metres([
        board[k] for k in ("width_mm", "thickness_mm", "pitch_mm",
                           "pocket_diameter_mm", "pocket_depth_mm")])
    count = board["count"]
    bottom = board.get("pocket_floor_diameter_mm", board["pocket_diameter_mm"]) / 1000
    if not (0 < depth < thickness and 0 < bottom <= diameter < pitch
            and (count - 1) * pitch + diameter < width):
        raise ValueError("Pockets must fit within the plate, below its top and above its base.")
    centers = (np.arange(count) - (count - 1) / 2) * pitch
    files = {}
    floor = thickness - depth
    board_body = ET.SubElement(world, "body", name="gomoku_board")
    if board.get("mesh"):
        print_mesh(assets, "printed_board", board["mesh"])
        visual = dict(type="mesh", mesh="printed_board")
    else:
        coords = np.linspace(-width / 2, width / 2, 513)
        delta = abs(coords[:, None] - centers).min(axis=1)
        radius = np.hypot(delta, delta[:, None])
        bevel = max((diameter - bottom) / 2, width / (len(coords) - 1))
        elevation = np.clip((radius - diameter / 2 + bevel) / bevel, 0, 1)
        image = io.BytesIO()
        Image.fromarray(np.uint8(255 * elevation)).save(image, format="PNG")
        files["pockets.png"] = image.getvalue()
        ET.SubElement(assets, "hfield", name="pockets", file="pockets.png",
                      size=numbers([width / 2, width / 2, depth, floor]))
        visual = dict(type="hfield", hfield="pockets", pos=numbers([0, 0, floor]))
    ET.SubElement(board_body, "geom", **visual, name="board",
                  rgba=numbers(board.get("rgba", [.90, .89, .85, 1])),
                  contype="0", conaffinity="0")
    hidden = dict(group="3", rgba="0 0 0 0")
    ET.SubElement(world, "geom", type="box", name="pocket_floor", **hidden,
                  pos=numbers([0, 0, floor/2]), size=numbers([width/2, width/2, floor/2]))
    segments = 32 if diameter != bottom else 16
    angle = np.linspace(0, 2 * np.pi, segments + 1)
    directions = np.column_stack([np.cos(angle), np.sin(angle)])
    outer = directions * (pitch / 2 / abs(directions).max(axis=1))[:, None]
    for i in range(segments):
        vertices = []
        for z, d in ((0, bottom), (depth, diameter)):
            vertices.extend([*point, z] for point in (
                directions[i] * d / 2, outer[i], outer[i+1], directions[i+1] * d / 2))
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
    # Notation is fixed to the board even when a camera moves.
    for row, y in enumerate(centers, start=1):
        for col, x in enumerate(reversed(centers)):
            for i in range(segments):
                ET.SubElement(world, "geom", type="mesh", mesh=f"rim_{i}",
                              pos=numbers([x, y, floor]), **hidden)
            ET.SubElement(world, "site", name=f"{chr(65+col)}{row}",
                          pos=numbers([x, y, thickness-depth]), size=".001",
                          group=str(BOARD_SITE_GROUP))
    return files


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
    return mount


def screwless_frame(world, assets, cfg):
    # Mesh origins are the assembly datums in mm. The head indexes independently
    # of the desk clamp; the upper keeper turns with the head.
    frame = ET.SubElement(world, "body", name="c920e_frame", pos=numbers(metres(cfg["base_mm"])),
                          euler=numbers([0, 0, np.radians(cfg["base_yaw_deg"])]))
    head = ET.SubElement(frame, "body", name="c920e_head", pos=".015 0 .264",
                         euler=numbers([0, 0, np.radians(cfg["head_yaw_deg"])]))
    for part in ("clamp", "wedge", "mast", "head", "key"):
        print_mesh(assets, "frame_" + part, part + ".stl")
    def piece(body, mesh, xyz, color):
        ET.SubElement(body, "geom", type="mesh", mesh="frame_" + mesh,
                      pos=numbers(metres(xyz)), rgba=color)
    plastic, keys = ".22 .27 .29 1", ".68 .42 .22 1"
    piece(frame, "clamp", [0, 0, 0], plastic)
    piece(frame, "wedge", [0, 0, -45.99], keys)
    for z in (40, 152):
        piece(frame, "mast", [15, 0, z], plastic)
        piece(frame, "key", [28, 0, z + 12.4], keys)
    piece(head, "head", [0, 0, 0], plastic)
    piece(head, "key", [13, 0, 12.4], keys)


def add_adhesive_cameras(world, assets, cfg):
    print_mesh(assets, "adhesive_stand", cfg["stand_mesh"])
    for camera in cfg["cameras"]:
        frame = ET.SubElement(world, "body", name=camera["camera"] + "_stand",
                              pos=numbers(metres(camera["base_mm"])),
                              euler=numbers([0, 0, np.deg2rad(camera["yaw_deg"])]))
        ET.SubElement(frame, "geom", type="mesh", mesh="adhesive_stand",
                      rgba=numbers(cfg.get("stand_rgba", [.22, .27, .29, 1])))
        lens = np.array(camera["lens_local_mm"])
        tilt = np.deg2rad(camera["tilt_down_deg"])
        forward = np.array([np.cos(tilt), 0, -np.sin(tilt)])
        large = camera["device"] == "C920e"
        mount = add_camera(frame, dict(camera, lens_mm=lens, target_mm=lens + forward * 100,
                                       image_right=[0, -1, 0]),
                           [.047, .014, .013] if large else [.015, .015, .006])
        # Approximate the camera attachments around the inclined 12 mm printed lip.
        if large:
            box(mount, [0, -.020, .013], [.019, .010, .009], DARK)
            box(mount, [0, -.045, .004], [.018, .018, .003], DARK)
            box(mount, [0, -.046, .022], [.018, .019, .003], DARK)
        else:
            box(mount, [0, -.017, .015], [.012, .008, .008], DARK)


def add_rig(world, assets, cfg):
    if "cameras" in cfg:
        add_adhesive_cameras(world, assets, cfg)
        return
    post, boom = cfg["post"], cfg["boom"]
    base, lens = metres(post["base_mm"]), metres(post["lens_mm"])
    height = lens[2] + .021
    box(world, base + [0, 0, .003], [.022, .030, .003], DARK)
    box(world, base + [0, 0, height/2], [.013, .013, height/2], DARK)
    strut(world, base + [0, 0, height], lens + [.003, 0, .014], .006)
    if boom.get("mount") == "c920e_screwless":
        screwless_frame(world, assets, boom)
        camera = add_camera(world, boom, [.047, .014, .013])
        # Approximate the two jaws of the factory monitor clip either side of the printed lip.
        box(camera, [0, -.023, .016], [.020, .010, .011], DARK)
        box(camera, [0, -.043, .010], [.020, .014, .003], DARK)
        box(camera, [0, -.048, .029], [.018, .021, .003], DARK)
    else:
        base, elbow, lens = map(metres, [boom["base_mm"], boom["elbow_mm"], boom["lens_mm"]])
        box(world, base + [0, 0, -.014], [.016, .014, .027], DARK)
        for offset in (np.array([0, -.010, 0]), np.array([0, .010, 0])):
            strut(world, base + offset, elbow + offset, .005)
            strut(world, elbow + offset, lens + offset + [0, 0, .03], .005)
        add_camera(world, boom, [.045, .015, .012])
    add_camera(world, post, [.015, .015, .002])


def add_tray_geometry(tray, assets, cfg):
    print_mesh(assets, "printed_tray", cfg["mesh"])
    ET.SubElement(tray, "geom", name="tray_surface", type="mesh", mesh="printed_tray",
                  rgba=numbers(cfg.get("rgba", [.27, .47, .42, 1])), contype="0", conaffinity="0")
    # Separate convex pieces keep the low walls from filling the open interior.
    with np.load(WORKCELL_ASSETS / cfg["collision"]) as parts:
        for key, vertices in parts.items():
            mesh = "tray_" + key
            ET.SubElement(assets, "mesh", name=mesh, vertex=numbers(metres(vertices).ravel()),
                          inertia="convex")
            ET.SubElement(tray, "geom", name=mesh, type="mesh", mesh=mesh,
                          group="3", rgba="0 0 0 0")
    return cfg["floor_height_mm"] if "floor_height_mm" in cfg else cfg["pad_height_mm"]


def add_supply(world, assets, cfg):
    center = metres(cfg["center_mm"])
    yaw = np.deg2rad(cfg["yaw_deg"])
    pose = dict(pos=numbers(center), euler=numbers([0, 0, yaw]))
    if "mesh" in cfg:
        tray = ET.SubElement(world, "body", name="supply_tray", mocap="true", **pose)
        support = add_tray_geometry(tray, assets, cfg)
        if len(cfg["slots_xy_mm"]) == 1:
            position = metres([*cfg["slots_xy_mm"][0], support])
            ET.SubElement(tray, "site", name="single_tray_supply", pos=numbers(position),
                          size=".001", rgba="0 0 0 0")
    else:
        area = ET.SubElement(world, "body", name="supply_area", **pose)
        x, y = metres(cfg["size_mm"]) / 2
        half_line = cfg["line_width_mm"] / 2000
        ink = dict(rgba=".025 .025 .025 1", contype="0", conaffinity="0")
        # Slightly above the table to avoid flicker. Only the tabletop supports the cubes.
        for sign in (-1, 1):
            box(area, [0, sign * (y - half_line), .00005], [x, half_line, .00005], **ink)
            box(area, [sign * (x - half_line), 0, .00005],
                [half_line, y - 2 * half_line, .00005], **ink)
        support = 0.
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    xy = center[:2] + metres(cfg["slots_xy_mm"]) @ rotation.T
    return [(*point, center[2] + support / 1000) for point in xy], yaw


def stock_name(color, index):
    return f"stock_{color}_{index + 1}"


def add_table(world, table):
    x0, x1 = metres(table["x_limits_mm"])
    y0, y1 = metres(table["y_limits_mm"])
    thickness = table["thickness_mm"] / 1000
    height = table.get("height_mm", 750) / 1000
    if x0 >= x1 or y0 >= y1 or not 0 < thickness < height:
        raise ValueError("Invalid tabletop footprint, thickness or height.")
    box(world, [(x0+x1)/2, (y0+y1)/2, -thickness/2],
        [(x1-x0)/2, (y1-y0)/2, thickness/2], numbers(table.get("rgba", [.86, .86, .84, 1])), name="table")
    if "height_mm" in table:
        # Only the outer desk dimensions were measured. Inset square legs
        # leave the working edge clear for the arm's clamp.
        leg_color = numbers(table.get("leg_rgba", [.38, .39, .40, 1]))
        for i, x in enumerate((x0 + .035, x1 - .035)):
            for j, y in enumerate((y0 + .035, y1 - .035)):
                box(world, [x, y, -(height+thickness)/2], [.014, .014, (height-thickness)/2],
                    leg_color, name=f"table_leg_{i}_{j}")
    box(world, [0, 0, -height-.01], [2, 2, .01], ".47 .46 .44 1", name="floor")


def add_arm_clamp(world, table, arm):
    axis, edge_index, yaw = {
        "left": (0, 0, 0), "front": (1, 0, 90),
        "right": (0, 1, 180), "back": (1, 1, -90),
    }[arm.get("clamp_edge", "left")]
    axes = ("x_limits_mm", "y_limits_mm")
    origin = metres(arm["base_mm"][:2])
    origin[axis] = table[axes[axis]][edge_index] / 1000
    inward = np.zeros(2)
    inward[axis] = 1 if edge_index == 0 else -1
    rotation = numbers([0, 0, np.deg2rad(yaw)])
    underside = -table["thickness_mm"] / 1000
    top, bottom = .019, underside - .010
    box(world, [*(origin - .008 * inward), (bottom + top) / 2],
        [.008, .017, (top - bottom) / 2], DARK, name="arm_clamp_side", euler=rotation)
    box(world, [*(origin + .007 * inward), underside - .005],
        [.020, .017, .005], DARK, name="arm_clamp_jaw", euler=rotation)


def load_scene(layout=DEFAULT_LAYOUT, *, occupied=None, stone_color="white",
               reserve_cubes=False):
    cfg = json.loads(layout.read_text(encoding="utf-8"))
    count = cfg["board"]["count"]
    root = ET.Element("mujoco", model=f"SO-101 {count}x{count} board")
    ET.SubElement(root, "compiler", angle="radian", eulerseq="XYZ")
    option = ET.SubElement(root, "option", timestep=".002", integrator="implicitfast",
                           cone="elliptic")
    ET.SubElement(option, "flag", multiccd="enable")
    ET.SubElement(root, "statistic", center=".005 .015 .025", extent=".58")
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
    table = cfg.get("table", {"x_limits_mm": [-248, 542], "y_limits_mm": [-720, 720], "thickness_mm": 28})
    add_table(world, table)
    actuator = ET.SubElement(root, "actuator")
    arm = cfg["follower"]
    bodies = add_follower(world, assets, actuator, arm["base_mm"], arm["yaw_deg"],
                          arm.get("plastic_rgba", (.92, .92, .90, 1)))
    add_arm_clamp(world, table, arm)
    if cfg.get("wrist"):
        lens = metres(cfg["wrist"]["lens_mm"])
        strut(bodies["gripper"], [-.012, -.019, -.020], lens + [0, 0, .015], .004)
        add_camera(bodies["gripper"], cfg["wrist"], [.015, .015, .002])
    add_rig(world, assets, cfg)
    files = add_board(world, assets, cfg["board"])
    half_edge = cfg["stone"].get("edge_mm", 12) / 2000
    printed_stone = cfg["stone"].get("mesh")
    if printed_stone:
        print_mesh(assets, "printed_stone", cfg["stone"]["mesh"], scale=half_edge / 6)
    def cube(name, position, color, parked=False, yaw=0.):
        body = ET.SubElement(world, "body", name=name, pos=numbers(position),
                             euler=numbers([0, 0, yaw]),
                             gravcomp="1" if parked else "0")
        ET.SubElement(body, "freejoint", name=name + "_free")
        rgba = "0 0 0 0" if parked else numbers(cfg["stone"].get("rgba", CUBE_RGBA[color]))
        if printed_stone:
            ET.SubElement(body, "geom", type="mesh", mesh="printed_stone", name=name + "_print",
                          rgba=rgba, contype="0", conaffinity="0", mass="0")
        ET.SubElement(body, "geom", type="box", size=numbers([half_edge] * 3),
            pos=numbers([0, 0, half_edge]), name=name, rgba="0 0 0 0" if printed_stone else rgba,
            group="3" if printed_stone else "0",
            mass=str(cfg["stone"]["mass_g"] / 1000), friction=".85 .003 .0001", condim="4",
            priority="1", solref=".006 1", solimp=".98 .995 .0002")

    sites = {s.get("name"): s.get("pos").split() for s in world.findall("site")}
    supply = cfg.get("supply_area", cfg.get("tray"))
    if supply is not None:
        robot_slots, yaw = add_supply(world, assets, supply)
        if "pickup_tip_height_mm" in supply:
            ET.SubElement(ET.SubElement(root, "custom"), "numeric", name="supply_pick_tip_height",
                          data=str(supply["pickup_tip_height_mm"] / 1000))
        hand_slots = [(*xy, 0.) for xy in metres(cfg.get("hand_stock_xy_mm", []))]
        hand_color = "black" if stone_color == "white" else "white"
        history = {} if reserve_cubes else (occupied or {})
        stocks = [(hand_color, hand_slots, 0.)]
        if "supply_area" in cfg and len(robot_slots) == 1:
            cube("pickup_stone" if reserve_cubes else "stone", robot_slots[0], stone_color, yaw=yaw)
        else:
            stocks.insert(0, (stone_color, robot_slots, yaw))
        for color, slots, angle in stocks:
            used = list(history.values()).count(color)
            if color == stone_color and len(slots) == 1:
                used = 0
            for index in range(used, len(slots)):
                name = ("stone" if not reserve_cubes and color == stone_color and index == used
                        else stock_name(color, index))
                cube(name, slots[index], color, yaw=angle)
    else:
        supply = [*metres(cfg["stone"]["supply_xy_mm"]), .0001]
        marker = cfg["stone"].get("supply_marker")
        if marker:
            x, y = supply[:2]
            inner_half, half_line = metres([marker["inner_width_mm"], marker["line_width_mm"]]) / 2
            edge = inner_half + half_line
            # A thin visual mark on the table with no physical contact.
            for index, (dx, dy, hx, hy) in enumerate((
                (0, -edge, edge + half_line, half_line),
                (0, edge, edge + half_line, half_line),
                (-edge, 0, half_line, inner_half),
                (edge, 0, half_line, inner_half),
            )):
                box(world, [x + dx, y + dy, .00005], [hx, hy, .00005],
                    ".03 .03 .03 1", name=f"supply_marker_{index}", contype="0", conaffinity="0")
        if reserve_cubes:
            ET.SubElement(world, "site", name="cube_supply", pos=numbers(supply),
                          size=".001", rgba="0 0 0 0")
            if printed_stone:
                cube("pickup_stone", supply, stone_color)
        else:
            cube("stone", supply, stone_color)
    if reserve_cubes:
        # Each cell has a free cube. Unused ones wait below the table without
        # gravity or contact until a human or the robot introduces them.
        for cell, xyz in sites.items():
            cube("at_" + cell, [*map(float, xyz[:2]), -.4], "black", parked=True)
    else:
        for cell, color in (occupied or {}).items():
            cube("at_" + cell, np.asarray(sites[cell], dtype=float), color)
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="workcell_home")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), files)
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
