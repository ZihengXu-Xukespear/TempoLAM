import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]

def load_script(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/"scripts"/(name+".py"))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class ReleaseToolsTests(unittest.TestCase):
    def test_requirements_include_core(self):
        checker=load_script("check_environment")
        req=checker.requirements(ROOT/"environment/requirements-analysis.txt")
        self.assertEqual(req["torch"],"2.8.0")
        self.assertIn("scikit-learn",req)

    def test_robodojo_install_and_dry_run(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);repo=base/"upstream";(repo/"XPolicyLab").mkdir(parents=True)
            config=ROOT/"configs/robodojo_deploy.example.json"
            common=[sys.executable,str(ROOT/"scripts/run_robodojo.py"),"--robodojo-root",str(repo),"--config",str(config)]
            subprocess.run(common+["--stage","install-plugin"],check=True,capture_output=True)
            self.assertTrue((repo/"XPolicyLab/policy/TempoLAM/deploy.py").is_file())
            result=subprocess.run(common+["--stage","policy-server","--python",sys.executable,"--dry-run"],check=True,capture_output=True,text=True)
            command=json.loads(result.stdout)
            self.assertTrue(command[1].endswith("setup_policy_server.py"))
            result=subprocess.run(common+["--stage","evaluate","--python",sys.executable,"--dry-run"],check=True,capture_output=True,text=True)
            command=json.loads(result.stdout)
            self.assertEqual(command[command.index("--num_envs")+1],"1")
            self.assertEqual(subprocess.run(common+["--stage","install-plugin"],capture_output=True).returncode,1)

    def test_uvd_numerical_subset(self):
        try:
            from tempolam._vendor.uvd.decomp import embedding_decomp
        except ModuleNotFoundError as exc:
            if exc.name in {"scipy","sklearn"}:self.skipTest("Install analysis or uvd profile")
            raise
        import numpy as np
        trajectory=np.stack([np.linspace(0,1,60),np.sin(np.linspace(0,8,60))],axis=1)
        filled,meta=embedding_decomp(trajectory,min_interval=5)
        self.assertEqual(filled.shape,trajectory.shape)
        self.assertTrue(np.isfinite(filled).all())
        self.assertEqual(meta.milestone_indices[-1],59)
        self.assertEqual(meta.milestone_indices,sorted(set(meta.milestone_indices)))

if __name__=="__main__":unittest.main()
