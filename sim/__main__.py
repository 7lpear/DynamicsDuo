from argparse import ArgumentParser
from pathlib import Path

import mujoco
from PIL import Image

from .scene import DEFAULT_LAYOUT, load_scene


def main():
    parser = ArgumentParser(description="SO-101 tic-tac-toe MuJoCo workcell")
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--render", type=Path, metavar="DIRECTORY",
                        help="Save an overview and all configured RGB camera images, then exit.")
    output.add_argument("--export-mjb", type=Path, metavar="FILE",
                        help="Save a self-contained model for the standalone MuJoCo simulator.")
    args = parser.parse_args()
    model, data = load_scene(args.layout)
    if args.export_mjb:
        args.export_mjb.parent.mkdir(parents=True, exist_ok=True)
        mujoco.mj_saveModel(model, str(args.export_mjb))
        print(args.export_mjb)
        return
    mujoco.mj_step(model, data, nstep=100)
    if args.render is None:
        import mujoco.viewer as viewer
        viewer.launch(model, data)
        return

    args.render.mkdir(parents=True, exist_ok=True)
    overview = mujoco.MjvCamera()
    overview.lookat[:] = [.070, .025, .020]
    overview.distance = 1.0
    overview.azimuth = 14
    overview.elevation = -40
    with mujoco.Renderer(model, 480, 640) as renderer:
        cameras = [(model.cam(i).name, model.cam(i).name) for i in range(model.ncam)]
        for name, camera in [("overview", overview), *cameras]:
            renderer.update_scene(data, camera=camera)
            path = args.render / f"{name}.png"
            Image.fromarray(renderer.render()).save(path)
            print(path)


if __name__ == "__main__":
    main()
