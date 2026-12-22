import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tempolam.metrics import aggregate, aggregate_robodojo, validate_plan
from tempolam.tempo import retime_actions


def script(name):
    path = Path(__file__).resolve().parents[1]/"scripts"/(name+".py")
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EvaluationProtocolTests(unittest.TestCase):
    def test_uniform_retiming_of_turns_and_short_discrete_states(self):
        actions = np.random.default_rng(42).normal(size=(16,3))
        actions[:,2] = 0
        actions[[5,15],2] = 1
        source = np.vstack([np.zeros(2),actions[:,:2].cumsum(axis=0)])
        for speed,count in ((.75,21),(1.25,13)):
            with self.subTest(speed=speed):
                out = retime_actions(actions,speed,[0,1],[2])
                grid = np.linspace(0,16,count+1)
                reference = np.column_stack([np.interp(grid,np.arange(17),source[:,k]) for k in range(2)])
                self.assertEqual(out.shape,(count,3))
                np.testing.assert_allclose(out[:,:2].cumsum(axis=0),reference[1:],atol=1e-12)
                states=actions[(np.arange(count)*16)//count,2].copy()
                states[-1]=actions[-1,2]
                np.testing.assert_array_equal(out[:,2],states)
        self.assertEqual(out[:,2].sum(),1)  # compression omits the interior pulse

    def test_discrete_only_resampling_and_external_retimer_failure(self):
        changing = np.arange(16)[:,None]%2
        self.assertEqual(retime_actions(changing,1.25,[],[0]).shape,(13,1))
        np.testing.assert_array_equal(retime_actions(changing,20.,[0],[],incremental=False),changing[-1:])
        result = aggregate([{"task":"x","group":"CS","success":True},
                            {"task":"x","group":"CS","error":"too few ticks","protocol_ineligible":True}])
        self.assertFalse(result["complete"])
        self.assertEqual(result["protocol_ineligible"],1)
        self.assertIsNone(result["overall"])
        self.assertEqual(result["groups"],{})

    def test_odd_chunks_do_not_add_observations(self):
        class Policy:
            def reset(self):
                self.times=[];self.noise=[];self.commands=[]
            def observe(self,observation,time):
                self.times.append(time)
            def act(self):
                self.noise.append(float(torch.randn(())))
                # Padding may carry arbitrary values and must never constrain
                # the physical command retimer.
                return np.column_stack((np.ones(16), .1*np.arange(16), np.arange(16)))
            def record_executed(self,issued,start,end):
                self.commands.append(issued.tolist())
        class Environment:
            horizon=63
            control_hz=20.
            command_width=2
            def reset(self,seed):
                return {},{}
            def step(self,action):
                self.last_issued_command=action[:1]
                return {},False,{"success":False}
        policy = Policy()
        row = {"id":"A/0","seed":42,"intervention":"speed","schedule":[1,1,1.25,1.25,1.25]}
        config = {"observation_interval":.1,"motion_indices":[0,1],"discrete_indices":[2]}
        run = script("evaluate").rollout
        result=run(policy,Environment(),row,config)
        self.assertIsNone(result["error"])
        self.assertEqual(result["steps"],63)
        noise=policy.noise.copy()
        np.testing.assert_allclose(policy.times,np.arange(32)/10.)
        self.assertTrue(all(len(a)==1 for a in policy.commands))
        run(policy,Environment(),row,config)
        self.assertEqual(noise,policy.noise)

    def test_paper_task_counts_and_schedule(self):
        plan = [{"id":f"{task}/{i}","task":str(task),"group":"Composite-Seen","seed":42+i,
                 "protocol":"robocasa-tempo","intervention":"speed","schedule":[1,1,.75,.75]}
                for task in range(16) for i in range(25)]
        self.assertEqual(validate_plan(plan),"robocasa-tempo")
        rows=[dict(item,success=True) for item in plan]
        summarize=script("evaluate").rollout_summary
        summary=summarize(rows,plan,"robocasa-tempo",{})
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["overall"],100.)
        self.assertEqual(list(summary["groups"].values()),[100.])
        self.assertEqual(summary["retiming_scope"],"command_coordinates_only")
        with self.assertRaises(ValueError):
            summarize(rows[:-1],plan,"robocasa-tempo",{})
        with self.assertRaises(ValueError):
            validate_plan(plan[:-1])
        plan[0]["schedule"]=[1,.75,.75]
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_generalize_scene_weight_and_score_units(self):
        plan=[{"id":str(i),"task":"A","group":"Generalize","scene":"standard" if i<25 else "randomized"}
              for i in range(50)]
        rows=[dict(p,score=i/100,success=i<25) for i,p in enumerate(plan)]
        result=aggregate_robodojo(rows,plan)["groups"]["Generalize"]
        self.assertAlmostEqual(result["score"],24.5)
        self.assertEqual(result["sr"],50)
        rows[0]["scene"]="randomized"
        with self.assertRaises(ValueError):
            aggregate_robodojo(rows,plan)

    def test_split_exports_feed_retrieval_directly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for split in ("query","gallery"):
                name=root/(split+".npz")
                np.savez(name,pool=np.array([[1.,0.]]))
                Path(str(name)+".metadata.json").write_text(json.dumps([
                    {"trajectory":split,"task":"A","semantic":"grasp","target":"cup"}]))
            out=root/"report.json"
            argv=["evaluate_retrieval","--query-export",str(root/"query.npz"),
                  "--gallery-export",str(root/"gallery.npz"),"--encoder","pool","--output",str(out)]
            with patch.object(sys,"argv",argv):
                script("evaluate_retrieval").main()
            self.assertEqual(json.loads(out.read_text()),{"global":100.,"within_task":100.})
