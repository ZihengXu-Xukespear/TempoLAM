"""Official v2.1 schema, including encoded video and a real Parquet file."""
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from tempolam.robocasa_data import native_arrays, selected_episodes


HERE = Path(__file__).resolve().parents[1]
CAM = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
MODALITY = {}
for group, source, slices in [
    ("state", "observation.state", [("base_position", 0, 3), ("base_rotation", 3, 7),
                                    ("end_effector_position_relative", 7, 10),
                                    ("end_effector_rotation_relative", 10, 14), ("gripper_qpos", 14, 16)]),
    ("action", "action", [("base_motion", 0, 4), ("control_mode", 4, 5), ("end_effector_position", 5, 8),
                          ("end_effector_rotation", 8, 11), ("gripper_close", 11, 12)])]:
    MODALITY[group] = {name: dict(original_key=source, start=start, end=end) for name, start, end in slices}
MODALITY["video"] = {key: {"original_key": "observation.images."+key} for key in CAM}


def fixture(root, short=False):
    import av
    import pyarrow as pa
    import pyarrow.parquet as pq
    n = 6
    (root/"meta").mkdir(parents=True)
    info = dict(codebase_version="v2.1", robot_type="PandaOmron", fps=20, chunks_size=1000, total_episodes=1,
                data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")
    for name, data in [("info.json",info),("modality.json", MODALITY),("episodes.jsonl",dict(episode_index=0,length=n))]:
        (root/"meta"/name).write_text(json.dumps(data))
    (root/"meta/tasks.jsonl").write_text('{"task_index":0,"task":"Close the drawer."}\n{"task_index":1,"task":"CloseDrawer"}\n')
    state = np.array([[1,2,3,0,0,0,-1,5,6,7,0,0,1,0,.1,.2]]*n)
    (root/"data/chunk-000").mkdir(parents=True)
    table = pa.table(dict(episode_index=[0]*n, frame_index=list(range(n)), timestamp=np.arange(n)/20,
                     **{"observation.state":state.tolist(),"action":[list(range(12))]*n,
                        "annotation.human.task_description":[[0]]*n,"annotation.human.task_name":[[1]]*n}))
    pq.write_table(table, root/"data/chunk-000/episode_000000.parquet")
    for i, camera in enumerate(CAM):
        directory = root/"videos/chunk-000"/("observation.images."+camera)
        directory.mkdir(parents=True)
        with av.open(str(directory/"episode_000000.mp4"),"w") as container:
            stream = container.add_stream("libx264",rate=20)
            stream.width = stream.height = 16
            stream.pix_fmt = "yuv420p"
            for j in range(n-int(short and i==2)):
                rgb = np.zeros((16,16,3),np.uint8)
                rgb[:,:,i] = 180+j
                frame = av.VideoFrame.from_ndarray(rgb,format="rgb24")
                frame.pts = j
                frame.time_base = Fraction(1,20)
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)


class RoboCasaData(unittest.TestCase):
    def test_small_archive_download_and_reuse(self):
        import io
        import tarfile
        from unittest.mock import patch
        spec = importlib.util.spec_from_file_location("human300_download", HERE/"scripts/download_robocasa.py")
        dl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dl)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            payload = io.BytesIO()
            with tarfile.open(fileobj=payload,mode="w") as tf:
                for name in ("info.json","modality.json","episodes.jsonl","tasks.jsonl"):
                    member = tarfile.TarInfo("lerobot/meta/"+name)
                    member.size = 2
                    tf.addfile(member,io.BytesIO(b"{}"))
            payload.seek(0)
            row = dict(task="CloseDrawer",relative="v1.0/pretrain/atomic/CloseDrawer/20250819/lerobot",
                       url="https://utexas.box.com/shared/static/test.tar")
            with patch.object(dl.urllib.request,"urlopen",return_value=payload) as request:
                dl.download(row,base)
                dl.download(row,base)
                request.assert_called_once()
            self.assertTrue((base/row["relative"]/"meta/info.json").is_file())
            self.assertEqual(dl.REV,json.loads((base/row["relative"]/"human300-source.json").read_text())["revision"])

    def test_coordinates(self):
        state = [[1,2,3,0,0,0,-1,5,6,7,0,0,1,0,.1,.2]]
        s,a = native_arrays(state,[list(range(12))], MODALITY)
        np.testing.assert_allclose(s[0,:14], [5,6,7,0,0,np.pi,.1,.2,1,2,3,0,0,0],rtol=1e-6)
        np.testing.assert_array_equal(a[0,:12], [5,6,7,8,9,10,11,0,1,2,3,4])
        self.assertFalse(s[:,14:].any() or a[:,12:].any())

    def test_human300_filter(self):
        rows = [dict(episode_index=i) for i in range(104)]
        pick = selected_episodes(rows,None,0)
        self.assertEqual(len(pick),100)
        self.assertNotEqual(pick,rows[:100])
        excluded = next(r["episode_index"] for r in rows if r not in pick)
        with self.assertRaisesRegex(ValueError, "outside"):
            selected_episodes(rows,[excluded],0)

    @unittest.skipUnless(importlib.util.find_spec("av") and importlib.util.find_spec("pyarrow"),
                         "RoboCasa export requires optional pyarrow and av")
    def test_parquet_video_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fixture(d/"lerobot")
            cmd = [sys.executable,str(HERE/"scripts/export_robocasa.py"),"--dataset",str(d/"lerobot"),
                   "--task","CloseDrawer","--output-root",str(d/"out"),"--query-stride","2","--output-manifest"]
            subprocess.run(cmd+[str(d/"manifest.json")], check=True)
            entry, = json.loads((d/"manifest.json").read_text())
            subprocess.run(cmd+[str(d/"resume.json")], check=True)
            self.assertEqual(entry,json.loads((d/"resume.json").read_text())[0])
            self.assertEqual(entry["instruction"],"Close the drawer.")
            self.assertEqual(entry["supervised_transitions"],5)
            with np.load(d/"out"/entry["telemetry"]) as tele:
                self.assertEqual(tele["proprio"].shape,(6,60))
                np.testing.assert_array_equal(tele["query_indices"],[0,2,4])
            self.assertNotIn("cameras",entry)
            cameras = json.loads((d/"out"/entry["cameras_file"]).read_text())
            right = json.loads((d/"out"/entry["frames"]).read_text())
            self.assertEqual(len(right),6)
            self.assertEqual(Path(right[0]).resolve(),(d/"out"/cameras["video."+CAM[1]][0]).resolve())
            for i,camera in enumerate(CAM):
                with Image.open(d/"out"/cameras["video."+camera][0]) as im:
                    self.assertEqual(i,np.asarray(im).mean(axis=(0,1)).argmax())
            prior = d/"out"/entry["id"]/"export.json"
            old = json.loads(prior.read_text())
            old["entry"].pop("cameras_file")
            old["entry"]["cameras"] = cameras
            prior.write_text(json.dumps(old))
            subprocess.run(cmd+[str(d/"upgraded.json")],check=True)
            self.assertEqual(entry,json.loads((d/"upgraded.json").read_text())[0])

    @unittest.skipUnless(importlib.util.find_spec("av") and importlib.util.find_spec("pyarrow"),
                         "RoboCasa export requires optional pyarrow and av")
    def test_video_mismatch_leaves_no_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fixture(d/"lerobot",short=True)
            run = subprocess.run([sys.executable,str(HERE/"scripts/export_robocasa.py"),"--dataset",str(d/"lerobot"),
                                  "--task","CloseDrawer","--output-root",str(d/"out"),"--output-manifest",str(d/"m.json")],
                                 capture_output=True, text=True)
            self.assertNotEqual(run.returncode,0)
            self.assertIn("Video/control length mismatch",run.stderr)
            self.assertFalse((d/"m.json").exists())
            self.assertFalse((d/"out"/"CloseDrawer-ep000000").exists())
