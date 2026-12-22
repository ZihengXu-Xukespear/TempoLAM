import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from tempolam.robodojo_data import CAMERAS, GROUPS, TASK_GROUP, export_dataset, external_output, selection, source_name


class CatalogTests(unittest.TestCase):
    def test_roster_and_offline_plan(self):
        self.assertEqual([len(v) for v in GROUPS.values()], [12, 8, 8])
        self.assertEqual(len(TASK_GROUP), 28)
        self.assertEqual(selection()[1], "full")
        self.assertEqual(selection(["stack_bowls"])[1], "subset")
        for excluded in ("cover_blocks", "align_blocks", "dlc", "../stack_bowls"):
            with self.assertRaises(ValueError):
                selection([excluded])
        with self.assertRaisesRegex(ValueError, "outside"):
            external_output(Path(__file__).resolve().parent / "download", Path(__file__).resolve().parents[1])
        script = Path(__file__).resolve().parents[1] / "scripts" / "download_robodojo.py"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "unused"
            result = subprocess.run([sys.executable, str(script), "--output-root", str(out)],
                                    text=True, capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout)["files"], 2800)
            self.assertFalse(out.exists())


    def test_executed_download_writes_selection_receipt(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        import runpy

        script = Path(__file__).resolve().parents[1] / "scripts" / "download_robodojo.py"
        with tempfile.TemporaryDirectory() as tmp:
            def fake_fetch(repo, name, *, repo_type, revision, local_dir):
                self.assertEqual(repo_type, "dataset")
                self.assertEqual(len(revision), 40)
                path = local_dir / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
                return str(path)

            args = [str(script), "--output-root", tmp, "--tasks", "stack_bowls",
                    "--episodes-per-task", "2", "--workers", "1", "--execute"]
            with patch.object(sys, "argv", args), patch.dict(sys.modules, {
                    "huggingface_hub": SimpleNamespace(hf_hub_download=fake_fetch)}):
                runpy.run_path(str(script), run_name="__main__")
            [receipt] = Path(tmp).glob("robodojo-download-*.json")
            saved = json.loads(receipt.read_text())
            self.assertEqual((saved["files"], saved["bytes_on_disk"]), (2, 14))
            self.assertEqual(saved["tasks"], ["stack_bowls"])
            self.assertEqual(saved["selection"], "subset")


def write_fixture(root, episode, *, fps=25, encode=None, recorded=False):
    import h5py

    path = root / source_name("stack_bowls", episode)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h:
        h["instruction"] = "Stack the bowls"
        h["additional_info/frequency"] = fps
        for arm in ("left", "right"):
            poses = np.zeros((3, 7))
            poses[:, 0] = [0, 1, 3]
            poses[:, 3] = 2
            h[f"state/{arm}_ee_poses"] = poses
            if recorded:
                targets = poses.copy()
                targets[:, 0] = [7, 8, 9]
                h[f"action/{arm}_ee_poses"] = targets
            h[f"state/{arm}_arm_joint_states"] = np.arange(18).reshape(3, 6)
            h[f"state/{arm}_ee_joint_states"] = [0.1, 0.2, 0.3]
            h[f"action/{arm}_ee_joint_states"] = [0.8, 0.9, 0.4]
        for c, cam in enumerate(CAMERAS):
            rgb = np.zeros((3, 20, 20, 3), np.uint8)
            rgb[..., c] = 200
            name = f"vision/{cam}/colors"
            if encode is None:
                h[name] = rgb
            else:
                colors = h.create_dataset(name, (3,), dtype=h5py.vlen_dtype(np.dtype("uint8")))
                for t in range(3):
                    colors[t] = np.frombuffer(encode(rgb[t]), dtype=np.uint8)
    return path


@unittest.skipUnless(importlib.util.find_spec("h5py"), "install the simulation data profile")
class RawHDFTests(unittest.TestCase):
    def test_native_inputs_and_preparation(self):
        from test_robodojo import NativeTrajectoryTests
        import torch

        scripts = Path(__file__).resolve().parents[1] / "scripts"
        sys.path.insert(0, str(scripts))
        import prepare_robodojo

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "data" / "RoboDojo"
            for i in range(2):
                write_fixture(raw, i, recorded=i == 1)
            out = root / "export"
            rows = export_dataset(raw, out, root, ["stack_bowls"], 2)
            self.assertEqual({r["split"] for r in rows}, {"train", "val"})
            self.assertEqual({r["selection"] for r in rows}, {"subset"})
            self.assertEqual(rows, json.loads((out / "manifest.json").read_text()))
            recorded = json.loads((out / rows[1]["trajectory_json"]).read_text())
            self.assertEqual([p[0] for p in recorded["actions"]["right_ee_pos"]], [7, 8, 9])
            row = rows[0]
            self.assertEqual(row["image_keys"], list(CAMERAS))
            self.assertEqual(row["instruction"], "Stack the bowls.")
            self.assertNotIn("camera_frames", row)
            cameras = json.loads((out / row["camera_frames_file"]).read_text())
            for cam in CAMERAS:
                self.assertFalse(Path(cameras[cam][0]).is_absolute())
            paths = json.loads((out / row["frames"]).read_text())
            self.assertEqual(paths, [str((out / p).resolve()) for p in cameras["cam_head"]])
            with Image.open(paths[0]) as im:
                self.assertEqual(im.getpixel((0, 0)), (200, 0, 0))
            traj = json.loads((out / row["trajectory_json"]).read_text())
            self.assertEqual([v[0] for v in traj["actions"]["left_ee_pos"]], [1, 3, 3])
            self.assertEqual(traj["actions"]["right_gripper_pos"], [[0.8], [0.9], [0.4]])
            self.assertEqual(traj["proprios"]["left_ee_rotm"][0], [0, -1, 0, 0, 0, -1, 1, 0, 0])
            np.savez(out / "visual.npz", visual=np.zeros((3, 1536)), boundaries=[0, 2])
            np.save(out / "language.npy", np.ones(2560))
            row.update(camera_frames=cameras, visual_features_npz="visual.npz", language_npy="language.npy")
            resolved = prepare_robodojo.resolve_manifest_paths([row], out / "manifest.json")[0]
            reader = NativeTrajectoryTests().reader(30)

            class Processor:
                def apply_chat_template(self, *args, **kwargs):
                    return {"input_ids": torch.ones((1, 2), dtype=torch.long)}

            reader.processor = Processor()
            reader.image_factor, reader.image_max_pixels = 32, 160000
            cache_root = root / "cache"
            cached = prepare_robodojo.export_entry(reader, resolved, cache_root, 30, 25, "cpu")
            with np.load(cache_root / cached["features"]) as arrays:
                np.testing.assert_allclose(arrays["timestamps"], [0, 0.04, 0.08])
                self.assertEqual(arrays["proprio"].shape, (3, 60))
            batch = torch.load(cache_root / cached["native_batch_pattern"].format(index=0),
                               weights_only=True)
            self.assertEqual(batch["action"].shape, (1, 30, 60))
            self.assertEqual(batch["state"].shape, (1, 4, 60))

    def test_rejects_missing_sources_and_wrong_frequency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_fixture(root, 0, fps=30)
            with self.assertRaises(FileNotFoundError):
                export_dataset(root, root / "out", root, ["stack_bowls"], 2)
            write_fixture(root, 1)
            with self.assertRaisesRegex(ValueError, "30.0 Hz"):
                export_dataset(root, root / "out", root, ["stack_bowls"], 2)
            self.assertFalse((root / "out").exists())

    @unittest.skipUnless(os.environ.get("TEMPOLAM_XPOLICYLAB_ROOT"), "select a pinned XPolicyLab checkout")
    def test_official_jpeg_decoder(self):
        from tempolam.robodojo_data import image_decoder

        checkout = Path(os.environ["TEMPOLAM_XPOLICYLAB_ROOT"])
        image_decoder(checkout)
        from XPolicyLab.utils.process_data import encode_image_bit
        import cv2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(2):
                encode = encode_image_bit if i == 0 else lambda rgb: cv2.imencode(".jpg", rgb)[1].tobytes()
                write_fixture(root, i, encode=encode)
            rows = export_dataset(root, root / "out", checkout, ["stack_bowls"], 2)
            for row in rows:
                cameras = json.loads((root / "out" / row["camera_frames_file"]).read_text())
                for channel, camera in enumerate(CAMERAS):
                    with Image.open(root / "out" / cameras[camera][0]) as im:
                        pixel = np.asarray(im)[0, 0]
                        self.assertEqual(pixel.argmax(), channel)
                        self.assertGreater(pixel[channel], 190)


if __name__ == "__main__":
    unittest.main()
