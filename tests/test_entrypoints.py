import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from stereohand import cli, train, weights


ROOT = Path(__file__).resolve().parents[1]


class EntrypointTests(unittest.TestCase):
    def test_prepare_training_configs_preserves_branch_settings(self):
        script = ROOT / "scripts" / "prepare_temporal_configs.py"
        spec = importlib.util.spec_from_file_location("prepare_temporal_configs", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            run = Path(tmp) / "run"
            args = [
                "--assets", str(Path(tmp) / "assets"),
                "--data", str(Path(tmp) / "data"),
                "--storage-config", str(Path(tmp) / "storage.conf"),
                "--output", str(run),
                "--batch-size-per-gpu", "2",
            ]
            module.main(args)
            for stage in ("mano", "mask"):
                cfg = yaml.safe_load((run / f"{stage}.yaml").read_text())
                opt = json.loads((run / f"{stage}.json").read_text())
                self.assertEqual((cfg["batch_size"], cfg["global_batch_size"]), (2, 32))
                self.assertEqual(cfg["train_steps"], 300000)
                self.assertEqual((cfg["image_height"], cfg["image_width"], cfg["wilor_crop_size"]), (378, 518, 256))
                self.assertEqual(cfg["bbox_rescale_range"], [1.5, 1.5])
                self.assertEqual((cfg["lr"], cfg["min_lr"], cfg["weight_decay"], cfg["grad_clip_norm"]),
                                 (1e-5, 5e-7, 0.01, 1))
                self.assertEqual(cfg["train_mano_modules_only"], stage == "mano")
                self.assertEqual(cfg.get("train_detection_modules_only", False), stage == "mask")
                self.assertEqual(opt["random_num_views"], [8, 16])
                self.assertTrue(opt["temporal_loss"]["enabled"])
            with self.assertRaises(FileExistsError):
                module.main(args)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                module.main(args[:-1] + ["3"])

    def test_reconstruction_configs_use_paper_window_and_crop(self):
        for config in ("reconstruct.json", "reconstruct.non_temporal.json"):
            value = json.loads((ROOT / "configs" / config).read_text())
            hand = value["model"]["hand"]
            # This config field includes the reference; the paper counts it separately.
            self.assertEqual((value["n_his"] - 1, value["n_new"]), (2, 13))
            self.assertEqual(value["n_his"] + value["n_new"], 16)
            self.assertEqual((hand["image_height"], hand["image_width"], hand["wilor_crop_size"]),
                             (378, 518, 256))
            self.assertEqual(hand["bbox_rescale_range"], [1.5, 1.5])

    def test_training_preflight_rejects_missing_checkpoint_and_empty_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = ("pi3_checkpoint", "stereo_checkpoint", "frontend_checkpoint", "storage_config",
                     "temporal_initial_model", "temporal_initial_checkpoint")
            folders = ("pi3_repo", "stereo_repo")
            options = {key: str(root / key) for key in (*files, *folders)}
            for key in files:
                Path(options[key]).touch()
            for key in folders:
                Path(options[key]).mkdir()
            manifest = root / "data.json"
            manifest.write_text(json.dumps({"scenes": [{"name": "example"}]}))
            cfg = SimpleNamespace(dataset_jsons=[manifest])
            train.validate_training_files(cfg, options)
            with self.assertRaisesRegex(FileNotFoundError, "temporal_initial_checkpoint"):
                train.validate_training_files(cfg, dict(options, temporal_initial_checkpoint="missing"))
            manifest.write_text('{"scenes": []}')
            with self.assertRaisesRegex(ValueError, "No completed stereo scenes"):
                train.validate_training_files(cfg, options)

    def test_sequence_preflight_uses_the_manifest_override(self):
        class Sequence:
            def __len__(self):
                return 2

            def batch(self, ids):
                self.ids = ids
                return {"images": SimpleNamespace(shape=(1, 1, 3, 378, 518))}

        sequence = Sequence()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as stdout:
            config = Path(tmp) / "config.json"
            config.write_text('{"sequence":{"adapter":"prepared","manifest":"unused.json"}}')
            manifest = Path(tmp) / "my-sequence.json"
            with patch.object(cli, "make_sequence", return_value=sequence) as make_sequence:
                cli.main(["--config", str(config), "--sequence", str(manifest), "--check-sequence"])
            make_sequence.assert_called_once_with({"adapter": "local", "manifest": str(manifest.resolve())})
            self.assertEqual(sequence.ids, [0])
            self.assertEqual(json.loads(stdout.getvalue())["frames"], 2)

    def test_sequence_preflight_decodes_calibrated_left_and_right(self):
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as stdout:
            root = Path(tmp)
            config = root / "config.json"
            config.write_text("{}")
            manifest = root / "sequence.json"
            example = json.loads((ROOT / "configs" / "sequence.example.json").read_text())
            for eye in ("left", "right"):
                image = root / f"{eye}.png"
                self.assertTrue(cv2.imwrite(str(image), np.zeros((378, 518, 3), np.uint8)))
                for frame in example["frames"]:
                    frame[f"{eye}_image"] = image.name
            manifest.write_text(json.dumps(example))
            args = ["--config", str(config), "--sequence", str(manifest), "--check-sequence"]
            cli.main(args)
            self.assertEqual(json.loads(stdout.getvalue())["image_hw"], [378, 518])
            for eye in ("left", "right"):
                self.assertTrue(cv2.imwrite(str(root / f"{eye}.png"), np.zeros((28, 28, 3), np.uint8)))
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as stderr:
                cli.main(args)
            self.assertIn("expected [378, 518]", stderr.getvalue())

    def test_unpack_preserves_tensors_and_paths(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            config = root / "base.json"
            config.write_text(json.dumps({
                "model": {"inference_cache": "cache", "dinov2_repo": "dinov2"},
                "sequence": {"adapter": "local", "manifest": "sequence.json"},
            }))
            bundle = root / "bundle.pt"
            states = {
                key: {"example": torch.tensor([i], dtype=torch.float16)}
                for i, key in enumerate(weights.BRANCHES)
            }
            torch.save({"format": "stereohand-joint-v1", "states": states,
                        "steps": {"mask": {"step": 40000}, "mano": {"step": 110000}}}, bundle)
            out = root / "unpacked"
            target = weights.unpack(bundle, config, out)
            result = json.loads(target.read_text())
            self.assertEqual(result["sequence"]["manifest"], str(root / "sequence.json"))
            model = result["model"]
            self.assertNotIn("inference_cache", model)
            self.assertEqual(model["dinov2_repo"], str(root / "dinov2"))
            self.assertEqual((model["mask_step"], model["mano_step"]), (40000, 110000))
            self.assertEqual(model["mask_initial"], model["mask_checkpoint"])
            self.assertEqual(model["mano_initial"], model["mano_checkpoint"])
            for name, original in states.items():
                actual = torch.load(model[f"{name}_checkpoint"], weights_only=True)["model"]["example"]
                torch.testing.assert_close(actual, original["example"], rtol=0, atol=0)
            with self.assertRaises(FileExistsError):
                weights.unpack(bundle, config, out)

    def test_unpack_rejects_a_truncated_archive_without_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root / "incomplete.pt"
            bundle.write_bytes(b"PK\x03\x04")
            out = root / "out"
            with self.assertRaisesRegex(ValueError, "Invalid or incomplete checkpoint archive"):
                weights.unpack(bundle, root / "unused.json", out)
            self.assertFalse(out.exists())
