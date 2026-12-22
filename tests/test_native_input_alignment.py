import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from tempolam.native_inputs import ROBOCASA_CAMERAS, native_messages
from tempolam.policy import OnlinePolicy


def script(name):
    path = Path(__file__).resolve().parents[1]/"scripts"/(name+".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RecordingProcessor:
    def __init__(self):
        self.calls=[]

    def apply_chat_template(self, messages, *, state, **kwargs):
        self.calls.append(messages)
        return dict(state=torch.as_tensor(state),action_mask=torch.ones(1,16,60),
                    input_ids=torch.tensor([[7]]))


class NativeInputTests(unittest.TestCase):
    def test_online_and_exported_native_inputs_and_dense_targets(self):
        prepare=script("prepare_native_batches")
        keys=[pair[0] for pair in ROBOCASA_CAMERAS]
        n=24
        controls=np.arange(n*60,dtype=np.float32).reshape(n,60)
        observed=np.array([0,1,4,6,8,10,12,14,16,18,20,22,23])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rng=np.random.default_rng(17)
            pixels=rng.integers(0,256,size=(3,n,45,63,3),dtype=np.uint8)
            cameras={}
            for i in (2,0,1):
                names=[]
                for j,frame in enumerate(pixels[i]):
                    name=f"{i}-{j}.png"
                    Image.fromarray(frame).save(root/name)
                    names.append(name)
                cameras[keys[i]]=names
            np.savez(root/"features.npz",timestamps=np.arange(n)/20.,visual=np.zeros((n,1536)),
                     proprio=controls,commands=controls,language=np.zeros(2560),query_indices=[0,7],
                     boundaries=[0,n-1],observation_indices=observed)
            entries=[dict(id="e",task="task",split="train",features="features.npz",
                          cameras=cameras,instruction="Pick up the sponge.")]
            (root/"manifest.json").write_text(json.dumps(entries))
            processor=RecordingProcessor()
            argv=["prepare","--manifest",str(root/"manifest.json"),"--data-root",str(root),
                  "--processor","stub","--robot-type","robocasa365","--output",str(root/"cache"),
                  "--output-manifest",str(root/"result.json"),"--horizon","16","--history-stride","2"]
            tf=SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=lambda *a,**kw:processor))
            with patch.dict(sys.modules,{"transformers":tf}),patch.object(sys,"argv",argv):
                prepare.main()
            # Query 7 is off the observation grid. Keep its physical action
            # targets, using the four observations actually available by 7.
            cached=torch.load(root/"cache/e/7.pt",weights_only=True)
            torch.testing.assert_close(cached["action"][0],torch.from_numpy(controls[7:23]))
            torch.testing.assert_close(cached["state"][0],torch.from_numpy(controls[observed[:4]]))
            self.assertTrue(cached["loss_mask"].all())
            self.assertEqual(cached["native_input_recipe"]["history_source"],"observation_indices")
            manifest=json.loads((root/"result.json").read_text())
            self.assertEqual(cached["native_input_recipe"],manifest[0]["native_input_recipe"])
            self.assertEqual(manifest[0]["native_input_recipe"]["camera_keys"],keys)

            policy=OnlinePolicy.__new__(OnlinePolicy)
            policy.camera_keys=[keys[1],keys[2],keys[0]]
            policy.config={"robot_type":"robocasa365","horizon":16}
            policy.device="cpu";policy.processor=processor
            policy.frames=[dict(images={key:pixels[i,j] for i,key in enumerate(keys)},state=controls[j],
                                instruction=entries[0]["instruction"]) for j in observed[:4]]
            online_batch=policy.native_batch()
            torch.testing.assert_close(online_batch["state"],cached["state"])
            offline,online=[call[0]["content"] for call in processor.calls[-2:]]
            self.assertEqual([item["text"] for item in online if item["type"]=="text"],
                             ["Left camera: ","\nRight camera: ","\nWrist camera: ",
                              "\n\nGenerate robot actions for the task:\nPick up the sponge. /no_cot"])
            for i in range(3):
                for frame,online_im,offline_im in zip(observed[:4],online[2*i+1]["video"],offline[2*i+1]["video"]):
                    # 63×45, int(.95*size) -> 59×42, centered at (2,1).
                    expected=Image.fromarray(pixels[i,frame]).crop((2,1,61,43)).resize((63,45),Image.Resampling.BILINEAR)
                    np.testing.assert_array_equal(online_im,expected)
                    np.testing.assert_array_equal(offline_im,expected)

    def test_generic_cameras_and_legacy_history(self):
        frame=Image.new("RGB",(31,31))
        videos={k:[frame]*4 for k in ["third","first","second"]}
        content=native_messages(videos,"go","generic")[0]["content"]
        self.assertEqual([item["text"] for item in content[:6] if item["type"]=="text"],
                         ["third: ","first: ","second: "])
        self.assertIs(content[1]["video"][0],frame)
        history=script("prepare_native_batches").history_rows
        legacy=SimpleNamespace(arrays={})
        self.assertEqual(history(legacy,6,2),[0,2,4,6])
        with self.assertRaisesRegex(ValueError,"history-stride"):
            history(legacy,6,None)

    def test_robodojo_absolute_clock_offset_and_dropped_control_tick(self):
        prepare=script("prepare_robodojo")
        reader=SimpleNamespace(horizon=30,
            executed_commands=lambda traj,queries:[(i/25,(i+1)/25,np.zeros(60)) for i in range(3)],
            batch=lambda *a,**k:{"state":torch.zeros(1,4,60)},
            _state=lambda traj,i:np.zeros((1,60),np.float32))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"traj.json").write_text(json.dumps({"num_frames":4}))
            np.savez(root/"v.npz",visual=np.zeros((4,1536)),boundaries=[0,3])
            np.save(root/"lang.npy",np.zeros(2560))
            keys=["head","left","right"]
            ts=1700000000.+np.arange(4)/25
            row=dict(id="regular",task="A",split="train",instruction="go",image_keys=keys,
                     trajectory_json=str(root/"traj.json"),visual_features_npz=str(root/"v.npz"),
                     language_npy=str(root/"lang.npy"),camera_frames={k:[k]*4 for k in keys},timestamps=ts)
            result=prepare.export_entry(reader,row,root,30,25.,"cpu")
            with np.load(root/result["features"]) as data:
                np.testing.assert_array_equal(data["timestamps"],ts)
            row.update(id="dropped",timestamps=[0.,.04,.12,.16])
            with self.assertRaisesRegex(ValueError,"independently recorded command timeline"):
                prepare.export_entry(reader,row,root,30,25.,"cpu")
            self.assertFalse((root/"native_batches"/"dropped").exists())
