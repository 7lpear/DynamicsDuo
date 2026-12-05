"""Regressions for documented ACT output paths and explicit inference devices."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from .act_data import check, validate_rows, write_train_config
from .act_rollout import PlacementPolicy, evaluate, main
from .collect_act import DEFAULT_ROOT, SINGLE_COUNTS, plan
from .demos import CAMERAS


class ACTRuntimeChecks(unittest.TestCase):
    def test_single_target_export_checks_counts_and_split_separation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for spec in plan("single", 8101, "B2"):
                folder = root / spec["name"]
                folder.mkdir()
                (folder / "scene.json").write_text(json.dumps(dict(cameras=list(CAMERAS),
                    supply_pose_xyz_m_quat_wxyz=[spec["seed"]], initial_joint_rad=[0] * 6, occupied={})))
                rows.append(dict(scene=spec["name"], split=spec["split"], target="B2", observed="B2",
                                 success=True, replay_verified=True))
            validate_rows(root, rows, SINGLE_COUNTS, ["B2"])
            with self.assertRaisesRegex(ValueError, "Incomplete cell coverage"):
                validate_rows(root, rows[:-1], SINGLE_COUNTS, ["B2"])
            train_scene = root / rows[0]["scene"] / "scene.json"
            validation_scene = root / rows[50]["scene"] / "scene.json"
            validation_scene.write_text(train_scene.read_text())
            with self.assertRaisesRegex(ValueError, "shared across dataset splits"):
                validate_rows(root, rows, SINGLE_COUNTS, ["B2"])

    def test_evaluation_accepts_ten_scenes_at_one_target_and_rejects_duplicates(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "lerobot_B2"
            folder = dataset / "validation"
            folder.mkdir(parents=True)
            rows = [dict(scene=f"validation-{i}", target="B2", source_stage="single_B2") for i in range(10)]
            path = folder / "sources.json"
            path.write_text(json.dumps(rows))
            with patch("sim.act_rollout.PlacementPolicy", side_effect=RuntimeError("policy loading reached")):
                with self.assertRaisesRegex(RuntimeError, "policy loading reached"):
                    evaluate(root, root / "checkpoint", "validation", ["B2"], "cpu", root / "result", dataset=dataset)
            path.write_text(json.dumps(rows + [rows[0]]))
            with self.assertRaisesRegex(ValueError, "distinct held-out scenes"):
                evaluate(root, root / "checkpoint", "validation", ["B2"], "cpu", root / "result", dataset=dataset)

    def test_wrist_camera_checkpoint_is_rejected_before_weights_load(self):
        old_config = SimpleNamespace(type="act", temporal_ensemble_coeff=None,
            image_features={"observation.images.camera2": None, "observation.images.camera3": None})
        with patch("sim.act_rollout.PreTrainedConfig.from_pretrained", return_value=old_config), \
                patch("sim.act_rollout.ACTPolicy.from_pretrained") as load_weights:
            with self.assertRaisesRegex(ValueError, "Checkpoint cameras differ"):
                PlacementPolicy(Path("old_checkpoint"), "cpu")
        load_weights.assert_not_called()

    def test_generated_training_output_matches_documented_checkpoint(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_train_config(folder, DEFAULT_ROOT / "lerobot")
            config = json.loads((folder / "train_config.json").read_text())
            checkpoint = Path(config["output_dir"]) / "checkpoints/010000/pretrained_model"
            self.assertEqual(checkpoint, Path("outputs/train/gomoku_act_v1/checkpoints/010000/pretrained_model"))
            self.assertEqual(config["steps"], 10000)

    def test_cli_accepts_mps_and_passes_it_to_evaluation(self):
        with patch("sim.act_rollout.torch.backends.mps.is_available", return_value=True), \
                patch("sim.act_rollout.evaluate") as evaluate:
            main(["checkpoint", "--device", "mps", "--targets", "B2", "--out", "result"])
        evaluate.assert_called_once_with(DEFAULT_ROOT, Path("checkpoint"), "validation", ["B2"],
                                         "mps", Path("result"), 0, dataset=None, watch=False,
                                         grasp_guard="off", shuffle_seed=None, prompt_target=False)

    def test_cli_watch_uses_test_split_and_selected_dataset(self):
        with patch("sim.act_rollout.evaluate") as evaluate:
            main(["checkpoint", "--split", "test", "--watch", "--targets", "B2",
                  "--dataset", "lerobot_B2", "--grasp-guard", "retry", "--out", "result"])
        evaluate.assert_called_once_with(DEFAULT_ROOT, Path("checkpoint"), "test", ["B2"],
                                         "cpu", Path("result"), 0, dataset=Path("lerobot_B2"), watch=True,
                                         grasp_guard="retry", shuffle_seed=None, prompt_target=False)

    def test_forward_check_can_reuse_config_after_training_output_exists(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_train_config(folder, folder / "dataset")
            config_path = folder / "train_config.json"
            config = json.loads(config_path.read_text())
            output = folder / "existing_training_run"
            output.mkdir()
            config.update(output_dir=str(output))
            config["policy"]["device"] = "cpu"
            config_path.write_text(json.dumps(config))
            # Stop at dataset loading: validating this forward-only check must
            # not reject or modify the existing training directory.
            with patch("lerobot.datasets.factory.make_dataset", side_effect=RuntimeError("dataset loading reached")):
                with self.assertRaisesRegex(RuntimeError, "dataset loading reached"):
                    check(folder)
            self.assertEqual(list(output.iterdir()), [])

    def test_unavailable_mps_fails_before_reading_checkpoint(self):
        with patch("sim.act_rollout.torch.backends.mps.is_available", return_value=False), \
                patch("sim.act_rollout.PreTrainedConfig.from_pretrained") as load:
            with self.assertRaisesRegex(ValueError, "MPS is unavailable"):
                PlacementPolicy(Path("checkpoint"), "mps")
            with contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit) as exit:
                main(["checkpoint", "--device", "mps", "--out", "result"])
            self.assertEqual(exit.exception.code, 2)
            self.assertIn("--device cpu", error.getvalue())
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
