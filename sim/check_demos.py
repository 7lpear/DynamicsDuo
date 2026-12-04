"""Regression checks for synchronized recording, replay and placement scoring."""

from fractions import Fraction
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import av
import mujoco
import numpy as np

from .control import FPS, SampledTeacher, run_actions
from .collect_act import plan, share_model_snapshot
from .demos import CAMERAS, initial_scene, new_run, record, replay, restore
from .game import BOARD_SIZE, CELLS
from .scoring import PlacementJudge


class DemoChecks(unittest.TestCase):
    def test_model_sharing_preserves_bytes_and_keeps_different_models_separate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folders = [root / name for name in ("first", "same", "different")]
            for folder, content in zip(folders, (b"model-a", b"model-a", b"model-b")):
                folder.mkdir()
                (folder / "scene.mjb").write_bytes(content)
                share_model_snapshot(root, folder)
            self.assertTrue((folders[0] / "scene.mjb").samefile(folders[1] / "scene.mjb"))
            self.assertFalse((folders[0] / "scene.mjb").samefile(folders[2] / "scene.mjb"))
            (folders[0] / "scene.mjb").unlink()
            self.assertEqual((folders[1] / "scene.mjb").read_bytes(), b"model-a")
            self.assertEqual((folders[2] / "scene.mjb").read_bytes(), b"model-b")

    def test_single_target_plan_has_70_distinct_scenes_and_50_10_10_split(self):
        specs = plan("single", 8101, "B2")
        self.assertEqual(len(specs), 70)
        self.assertEqual(len({s["seed"] for s in specs}), 70)
        self.assertEqual(len({s["name"] for s in specs}), 70)
        self.assertEqual(Counter(s["split"] for s in specs), {"train": 50, "validation": 10, "test": 10})
        self.assertTrue(all(s["targets"] == ["B2"] and not s["occupied"] for s in specs))
        self.assertEqual(specs, plan("single", 8101))

    def test_full_plan_balances_each_cell_and_keeps_scenes_together(self):
        specs = plan("full", 8101)
        self.assertEqual(specs, plan("full", 8101))
        self.assertEqual(len({x["seed"] for x in specs}), len(specs))
        self.assertEqual({s["split"] for s in specs}, {"train", "test"})
        for split, count in (("train", 70), ("test", 10)):
            visits = Counter(t for x in specs if x["split"] == split for t in x["targets"])
            self.assertEqual(visits, Counter(dict.fromkeys(CELLS, count)))
        basic = Counter(s["targets"][0] for s in specs if s["split"] == "train" and "recovery" not in s)
        self.assertEqual(basic, Counter(dict.fromkeys(CELLS, 50)))
        for mode in ("offset", "displaced"):
            recovery = Counter(s["targets"][0] for s in specs if s.get("recovery") == mode)
            self.assertEqual(recovery, Counter(dict.fromkeys(CELLS, 10)))
        self.assertTrue(all(s["split"] == "train" for s in specs if "recovery" in s))
        for spec in specs:
            for target in spec["targets"]:
                self.assertNotIn(target, spec["occupied"])
                row, col = divmod(CELLS.index(target), BOARD_SIZE)
                distances = [max(abs(row - i // BOARD_SIZE), abs(col - i % BOARD_SIZE))
                             for i, cell in enumerate(CELLS) if cell in spec["occupied"]]
                if spec["kind"] == "neighbor":
                    self.assertEqual(min(distances), 1)
                elif spec["kind"] == "clear":
                    self.assertGreaterEqual(min(distances), 2)

    def test_seeded_fixture_records_realized_pose(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, initial = initial_scene(root, {}, seed=91, supply_mm=3, yaw_deg=5, arm_deg=2)
            scene = json.loads((root / "scene.json").read_text())
            data = restore(model, initial)
            np.testing.assert_array_equal(data.joint("stone_free").qpos,
                                          scene["supply_pose_xyz_m_quat_wxyz"])
            home = mujoco.MjData(model)
            np.testing.assert_array_equal(data.mocap_pos, home.mocap_pos)
            np.testing.assert_array_equal(data.mocap_quat, home.mocap_quat)
            offset = data.joint("stone_free").qpos[:2] - home.joint("stone_free").qpos[:2]
            self.assertGreater(np.linalg.norm(offset), 0)
            self.assertLessEqual(np.abs(offset).max(), .003)
            np.testing.assert_array_equal(data.ctrl, scene["initial_joint_rad"])
            self.assertTrue(np.any(data.ctrl != model.key_ctrl[0]))
            self.assertLessEqual(np.abs(data.ctrl - model.key_ctrl[0]).max(), np.deg2rad(2))

    def test_displaced_stock_stays_inside_fixed_marking(self):
        with TemporaryDirectory() as tmp:
            model, initial = initial_scene(Path(tmp), {}, seed=17, supply_mm=40,
                                           yaw_deg=75, recovery="displaced")
            data = restore(model, initial)
            area = data.body("supply_area")
            np.testing.assert_allclose(area.xpos, [.028, -.122, 0.])
            cube = data.geom("stone")
            extent = abs(cube.xmat.reshape(3, 3)[:2, :2]) @ model.geom("stone").size[:2]
            self.assertTrue(np.all(abs(cube.xpos[:2] - area.xpos[:2]) + extent <= .0075 + 1e-9))

    def test_batch_is_published_only_on_completion(self):
        with TemporaryDirectory() as tmp:
            destination = Path(tmp) / "batch"
            with self.assertRaises(RuntimeError):
                with new_run(destination) as staging:
                    (staging / "incomplete").touch()
                    raise RuntimeError("interrupted")
            self.assertEqual(list(Path(tmp).iterdir()), [])
            with new_run(destination) as staging:
                (staging / "complete").touch()
            with self.assertRaises(ValueError):
                with new_run(destination):
                    self.fail("A new batch must not replace a recording")
            self.assertTrue((destination / "complete").exists())

    def test_record_and_replay_without_teacher(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            occupied = {"A1": "black"}
            model, initial = initial_scene(root, occupied)
            # A short non-placing sequence exercises the real video, file and
            # physics interfaces while also checking that a failure is retained.
            data = restore(model, initial)
            actions = np.tile(data.ctrl, (3, 1))
            actions[:, 0] += [.01, .02, .03]
            with patch.object(SampledTeacher, "motion_frames", return_value=iter(actions)):
                result = record(root, model, initial, occupied, "B2")
            self.assertEqual(result["status"], "grasp_failed")
            directory = root / "B2"
            with np.load(directory / "trajectory.npz") as trajectory:
                np.testing.assert_array_equal(trajectory["state_rad"][0], data.qpos[:6])
                np.testing.assert_array_equal(trajectory["action_rad"], actions)
                np.testing.assert_allclose(trajectory["time_s"], [0, .034, .066], atol=1e-10)
                np.testing.assert_array_equal(trajectory["goal_xy"], np.zeros((3, 2)))
            for camera in CAMERAS:
                with av.open(str(directory / f"{camera}.mp4")) as video:
                    stamps = [frame.pts * frame.time_base for frame in video.decode(video=0)]
                self.assertEqual(stamps, [Fraction(i, FPS) for i in range(3)])
            with patch.object(SampledTeacher, "motion_frames", side_effect=AssertionError):
                report = replay(directory)
            self.assertTrue(report["matches_recording"], report)
            self.assertEqual(report["result"], result)

    def test_judge_detects_wrong_target_and_disturbed_neighbor(self):
        with TemporaryDirectory() as tmp:
            occupied = {"B3": "black"}
            model, initial = initial_scene(Path(tmp), occupied)
            data = restore(model, initial)
            actions = SampledTeacher(model, data).motion_frames("C3", "stone")
            self.assertTrue(run_actions(model, data, "C3", occupied, actions)["success"])
            judge = PlacementJudge(model, data)
            wrong = judge.result("B2", occupied, "stone", lifted=True)
            self.assertEqual((wrong["success"], wrong["observed"]), (False, "C3"))
            data.joint("at_B3_free").qpos[0] += .03
            mujoco.mj_forward(model, data)
            disturbed = judge.result("C3", occupied, "stone", lifted=True)
            self.assertEqual(disturbed["status"], "previous_stone_displaced")
            self.assertEqual(disturbed["displaced"], ["B3"])


if __name__ == "__main__":
    unittest.main()
