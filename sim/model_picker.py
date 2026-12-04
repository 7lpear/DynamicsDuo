"""Discover local board and robot policy checkpoints and select a pair in the board window."""

import json
import os
from pathlib import Path
from tkinter import filedialog, ttk

from .board_policy import BUNDLED_BOARD
from .scene import CAMERAS


def discover_models(root):
    boards = {"자가대국 Q-learning · 기본": BUNDLED_BOARD, "규칙 기반": None}
    arms = {"역기구학 (IK) · 기본": None}
    excluded = 0
    for directory, children, files in os.walk(root):
        children[:] = sorted(name for name in children if not name.startswith(".") and name != "training_state")
        folder = Path(directory)
        if "pyvenv.cfg" in files:
            children.clear()
            continue
        for file in sorted(files):
            if file.endswith(".ttt.json") and (folder / file).resolve() != BUNDLED_BOARD:
                boards[(folder / file).relative_to(root).as_posix()] = (folder / file).resolve()
        if "config.json" not in files or "model.safetensors" not in files:
            continue
        try:
            config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            inputs = config["input_features"]
            cameras = {key for key in inputs if key.startswith("observation.images.")}
            expected = {"observation.images." + name for name in CAMERAS}
            policy_type = config["type"]
            if policy_type == "act":
                valid_policy = (config.get("temporal_ensemble_coeff") is None and cameras == expected
                                and all(inputs[name]["shape"] == [3, 480, 640] for name in cameras))
                policy_label = "ACT"
            elif policy_type == "smolvla":
                valid_policy = (cameras in (expected, expected | {"observation.images.camera2"})
                                and config.get("empty_cameras", 0) == 0 and config.get("n_obs_steps", 1) == 1
                                and not config.get("use_peft"))
                policy_label = "SmolVLA"
            else:
                valid_policy = False
            compatible = (valid_policy and inputs["observation.state"]["shape"] == [8]
                          and config["output_features"]["action"]["shape"] == [6]
                          and {"policy_preprocessor.json", "policy_postprocessor.json"}.issubset(files))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            compatible = False
        if compatible:
            label = folder.relative_to(root).as_posix() if folder != root else folder.name
            arms[f"{policy_label} · {label}"] = folder.resolve()
        else:
            excluded += 1
    return boards, arms, excluded


class ModelPicker(ttk.LabelFrame):
    def __init__(self, parent, game, directory):
        super().__init__(parent, text="시연 모델", padding=8)
        self.game = game
        self.directory = Path(directory).resolve()
        self.waiting = None
        self.displayed = None
        self.last_attempt = None
        self.columnconfigure(1, weight=1)
        self.board_box = self.combo("삼목 착수", 0)
        self.arm_box = self.combo("로봇팔", 1)
        folder_tools = ttk.Frame(self)
        folder_tools.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self.browse_button = ttk.Button(folder_tools, text="폴더 선택…", command=self.browse)
        self.browse_button.pack(side="left")
        self.refresh_button = ttk.Button(folder_tools, text="새로고침", command=self.refresh)
        self.refresh_button.pack(side="left", padx=4)
        self.apply_button = ttk.Button(folder_tools, text="시연 시작", command=self.apply)
        self.apply_button.pack(side="right")
        self.path_label = ttk.Label(self, wraplength=360)
        self.path_label.grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self.message = ttk.Label(self, wraplength=360, foreground="#155943")
        self.message.grid(row=4, column=0, columnspan=2, sticky="w")
        self.boards, self.arms = {}, {}
        self.refresh()

    def combo(self, label, row):
        ttk.Label(self, text=label).grid(row=row, column=0, padx=(0, 8), sticky="w")
        box = ttk.Combobox(self, state="readonly", width=36)
        box.grid(row=row, column=1, sticky="ew", pady=2)
        return box

    def browse(self):
        path = filedialog.askdirectory(parent=self, title="시연 모델 폴더 선택",
                                       initialdir=self.directory if self.directory.is_dir() else Path.cwd())
        if path:
            self.directory = Path(path)
            self.refresh()

    def refresh(self):
        _, active_board, active_arm, *_ = self.game.model_state
        board = self.boards.get(self.board_box.get(), active_board)
        arm = self.arms.get(self.arm_box.get(), active_arm)
        self.boards, self.arms, excluded = discover_models(self.directory)
        for box, choices, selected, active in ((self.board_box, self.boards, board, active_board),
                                               (self.arm_box, self.arms, arm, active_arm)):
            if active not in choices.values():
                choices[f"현재 모델 · {active.name}"] = active
            if selected not in choices.values():
                selected = active
            box.configure(values=tuple(choices))
            box.set(next(label for label, path in choices.items() if path == selected))
        suffix = f" · 호환되지 않는 체크포인트 {excluded}개" if excluded else ""
        self.path_label.configure(text=f"폴더  {self.directory}{suffix}")

    def selected(self):
        return self.boards[self.board_box.get()], self.arms[self.arm_box.get()]

    def apply(self):
        self.waiting = self.game.model_state[-1]
        self.last_attempt = self.selected()
        self.sync()
        self.message.configure(text="선택한 모델을 불러오는 중…")
        self.update_idletasks()
        self.game.apply_models(*self.last_attempt)

    def sync(self):
        ready, board, arm, error, revision = self.game.model_state
        if revision != self.waiting:
            self.waiting = None
        moving = self.game.pending is not None
        busy = moving or self.waiting is not None
        selected = self.selected()
        dirty = selected != (board, arm)
        enabled = ready and not dirty and not busy
        signature = (ready, selected, dirty, busy, revision, self.game.status)
        if signature == self.displayed:
            return enabled
        self.displayed = signature
        for button in (self.browse_button, self.refresh_button):
            button.configure(state="disabled" if busy else "normal")
        for box in (self.board_box, self.arm_box):
            box.configure(state="disabled" if busy else "readonly")
        self.apply_button.configure(text="선택 적용" if ready else "시연 시작",
                                    state="disabled" if busy or (ready and not dirty) else "normal")
        if self.waiting is None:
            if error and selected == self.last_attempt:
                message = f"모델 적용 실패 · {error}"
            elif not ready:
                message = "두 모델을 고르고 시연 시작을 누르세요."
            elif dirty:
                message = "선택 적용을 누르면 다음 착수부터 사용합니다."
            else:
                message = self.game.status[1]
            self.message.configure(text=message)
        return enabled
