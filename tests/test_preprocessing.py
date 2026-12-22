import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from tempolam.preprocessing import action_statistics,normalize_commands

class PreprocessingTests(unittest.TestCase):
    def test_native_normalization(self):
        cfg={"mean":[1.,2.],"std":[2.,4.]}
        np.testing.assert_allclose(normalize_commands([[3.,6.]],cfg),[[1.,1.]])
        with self.assertRaises(ValueError):normalize_commands([[1.,2.,3.]],cfg)
        with self.assertRaises(ValueError):normalize_commands([[1.,2.]],dict(cfg,std=[-1.,4.]))

    def test_robocasa_processor_tables_and_padding(self):
        mean=np.zeros((16,60),dtype=np.float32)
        std=np.zeros_like(mean)
        std[:,:12]=1.
        raw=np.arange(3*60,dtype=np.float32).reshape(3,60)
        for table in ({"mean":mean,"std":std},{"mean":mean[None],"std":std[None]}):
            result=normalize_commands(raw,table)
            self.assertEqual(result.shape,(3,60))
            np.testing.assert_array_equal(result[:,:12],raw[:,:12])
            np.testing.assert_array_equal(result[:,12:],0.)
        cutoff=normalize_commands([[7.,9.]],{"mean":[0.,0.],"std":[1e-5,3.]})
        np.testing.assert_array_equal(cutoff,[[0.,3.]])

    def test_time_varying_statistics_never_silently_take_the_first_row(self):
        mean=np.zeros((1,16,60),dtype=np.float32)
        std=np.ones_like(mean)
        for table,key in ((mean,"mean"),(std,"std")):
            changed=table.copy()
            changed[0,3,0]+=1.
            cfg=dict(mean=mean,std=std)
            cfg[key]=changed
            with self.assertRaisesRegex(ValueError,"chunk offset"):
                action_statistics(cfg)

    def test_assemble_episode_uses_native_processor_table(self):
        import torch
        path=Path(__file__).resolve().parents[1]/"scripts"/"assemble_episode.py"
        spec=importlib.util.spec_from_file_location("assemble_episode_test",path)
        script=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        std=torch.zeros(1,16,60)
        std[:,:,:12]=1.
        processor=SimpleNamespace(action_config={"robocasa365":{"mean":torch.zeros_like(std),"std":std}})
        tf=SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=lambda *a,**kw:processor))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            np.savez(root/"visual.npz",visual=np.zeros((3,1536)),boundaries=[0,2])
            np.savez(root/"telemetry.npz",timestamps=[0.,.05,.1],proprio=np.zeros((3,60)),
                     raw_commands=np.ones((3,60)),query_indices=[0])
            np.save(root/"language.npy",np.zeros(2560))
            out=root/"episode.npz"
            argv=["assemble_episode","--visual",str(root/"visual.npz"),"--telemetry",str(root/"telemetry.npz"),
                  "--language",str(root/"language.npy"),"--instruction","test","--xr1-checkpoint","stub",
                  "--robot-type","robocasa365","--output",str(out)]
            with patch.dict(sys.modules,{"transformers":tf}),patch.object(sys,"argv",argv):
                script.main()
            with np.load(out,allow_pickle=False) as result:
                np.testing.assert_array_equal(result["commands"][:,:12],1.)
                np.testing.assert_array_equal(result["commands"][:,12:],0.)
if __name__=="__main__":unittest.main()
