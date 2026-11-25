"""Windows DirectShow cameras in the order used to train the black-cube policy."""

import argparse


# The two identical INNO cameras are identified by their recording-time USB ports.
USB_PATHS = {
    "c920": "vid_046d&pid_08e5&mi_00",
    "inno1": "vid_0c45&pid_6367&mi_00#7&2bd3af6b&0&0000",
    "inno2": "vid_0c45&pid_6367&mi_00#7&6bf7252&0&0000",
}
POLICY_NAMES = {name: f"camera{i}" for i, name in enumerate(USB_PATHS, start=1)}
FPS = 30


def camera_indices(names):
    import cv2
    from cv2_enumerate_cameras import enumerate_cameras

    devices = list(enumerate_cameras(cv2.CAP_DSHOW))
    indices = {}
    for name in names:
        matches = [cam.index for cam in devices if USB_PATHS[name] in (cam.path or "").lower()]
        if len(matches) != 1:
            raise ValueError(f"{name}: 카메라와 허브의 USB 위치를 확인하세요.")
        index = matches[0]
        if index in indices.values():
            raise ValueError(f"Multiple cameras resolved to DirectShow index {index}.")
        indices[name] = index
    return indices


def camera_configs():
    return {
        name: dict(index_or_path=index, width=640, height=480, fps=FPS, fourcc="MJPG")
        for name, index in camera_indices(USB_PATHS).items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=USB_PATHS)
    args = parser.parse_args()
    try:
        print(camera_indices([args.name])[args.name])
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
