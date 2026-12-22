import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tempolam.data import Episode
from tempolam.models import ModelConfig, TempoLAMCore
from tempolam.runtime import RuntimeState, command_summary, observe, step
from tempolam.training import replay_window


def script(name):
    path=Path(__file__).resolve().parents[1]/"scripts"/(name+".py")
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ObservationTimelineTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root=Path(self.folder.name)
        ticks=np.arange(49)
        self.arrays=dict(timestamps=ticks/20.,visual=ticks[:,None].astype("f"),
                         proprio=np.zeros((49,1),"f"),commands=(1.-2.*(ticks%2))[:,None].astype("f"),
                         boundaries=[0,16,32,48],query_indices=[0,16,32],language=np.ones(2,"f"))
        self.entry=dict(id="demo",task="example",split="val",features="demo.npz")
        self.stats=dict(proprio_mean=[0.],proprio_std=[1.],effect_scale=[1.])

    def episode(self,**updates):
        np.savez(self.root/"demo.npz",**dict(self.arrays,**updates))
        return Episode(self.entry,self.root)

    def test_sparse_visual_history_and_full_rate_commands(self):
        ep=self.episode(observation_indices=np.arange(0,49,2))
        np.testing.assert_array_equal(ep.observed_between(0,16),np.arange(2,17,2))
        np.testing.assert_allclose(ep.times[ep.observation_history(16,8)],np.arange(1,9)/10.)
        np.testing.assert_allclose(ep.times[ep.observation_history(16,4)],[.5,.6,.7,.8])
        np.testing.assert_array_equal(ep.observation_history(2,4),[0,0,0,2])
        np.testing.assert_array_equal(ep.observation_history(2,4,pad=False),[0,2])
        bounds=ep.command_history(16)
        features=command_summary(bounds,.8,0,.5,1,torch.zeros(1))
        torch.testing.assert_close(features,torch.tensor([0.,1.]),atol=1e-6,rtol=1e-6)
        targets=script("prepare_native_batches").action_targets
        _,commands,valid=targets(ep.tensors["commands"],16,16,torch.ones(1,16,1))
        torch.testing.assert_close(commands[0,:,0],torch.tensor([1.,-1.]*8))
        self.assertTrue(valid.all())
        self.assertAlmostEqual(ep.times[32]-ep.times[16],.8)

    def test_legacy_cache_and_invalid_observation_queries(self):
        legacy=self.episode()
        np.testing.assert_array_equal(legacy.observation_indices,np.arange(49))
        np.testing.assert_array_equal(legacy.observation_history(16),[13,14,15,16])
        for rows in ([2,4],[0,4,2],[0,2,2],[0,2,49],[0.,2.5],[]):
            with self.subTest(rows=rows),self.assertRaisesRegex(ValueError,"observation_indices"):
                self.episode(observation_indices=rows)
        sparse=self.episode(observation_indices=np.arange(0,49,2),query_indices=[0,15,32])
        self.assertEqual(sparse.latest_observation_index(15),14)
        with self.assertRaisesRegex(ValueError,"query_indices"):
            self.episode(query_indices=[0.,2.5,32.])

    def test_batch_recipe_identity_and_unmarked_legacy_caches(self):
        ep=self.episode()
        ep.meta["native_batch_pattern"]="native-{index}.pt"
        path=self.root/"native-0.pt"
        torch.save({"action":torch.ones(1)},path)
        torch.testing.assert_close(ep.native_batch(0)["action"],torch.ones(1))
        ep.meta["native_input_recipe"]={"history":"observed"}
        with self.assertRaisesRegex(ValueError,"preprocessing recipe"):
            ep.native_batch(0)
        torch.save({"native_input_recipe":{"history":"observed"}},path)
        self.assertEqual(ep.native_batch(0)["native_input_recipe"],ep.meta["native_input_recipe"])

    def test_train_calibration_and_diagnostics_on_observed_rows(self):
        grid=np.arange(0,49,2)
        visual=self.arrays["visual"].copy()
        visual[3]=1003.;visual[7]=2007.
        queries=[0,2,3,4,7,16,32]
        ep=self.episode(observation_indices=grid,query_indices=queries,
                        boundaries=[0,3,7,48],visual=visual)
        core=TempoLAMCore(ModelConfig(visual_dim=1,proprio_dim=1,action_dim=1,language_dim=2,token_dim=4))
        bridge=SimpleNamespace(loss=lambda batch,er,tr:er.square().mean()+tr.square().mean())
        action_rows=[]
        def native_batch(ep,index):
            action_rows.append(index)
            return {}
        with torch.no_grad(),patch("tempolam.training.observe",wraps=observe) as seen, \
             patch("tempolam.training.step",wraps=step) as decisions, \
             patch("tempolam.training.F.huber_loss",wraps=torch.nn.functional.huber_loss) as effects:
            replay_window(core,bridge,ep,0,len(queries),self.stats,batch_provider=native_batch)
        np.testing.assert_allclose([call.args[-1] for call in seen.call_args_list],ep.times[grid[grid<=32]])
        self.assertEqual(action_rows,queries)
        clock=[0,.1,.1,.2,.3,.8,1.6]
        switches=[False,False,True,False,True,False,False]
        np.testing.assert_allclose([call.args[5] for call in decisions.call_args_list],clock)
        np.testing.assert_allclose([call.kwargs["decision_time"] for call in decisions.call_args_list],ep.times[queries])
        self.assertEqual([bool(call.args[8]) for call in decisions.call_args_list],switches)
        # Query row 3 is already at its boundary, but the encoder only sees
        # visual row 2 and commands ending no later than its timestamp (.10).
        self.assertAlmostEqual(decisions.call_args_list[2].args[6][-1][1],.1)
        self.assertEqual([call.args[2].item() for call in decisions.call_args_list],[0,2,2,4,6,16,32])
        # Targets alone use unseen dense visual values. Entry row 3 belongs
        # to [3,7), so its target is v7 - v3, including at query row 4.
        self.assertEqual([call.args[1].item() for call in effects.call_args_list],
                         [1003,1003,1004,1004,-1959,-1959,-1959])

        ck=self.root/"model.pt";manifest=self.root/"manifest.json"
        torch.save(dict(config=vars(core.config),variant="full",core=core.state_dict(),statistics=self.stats),ck)
        manifest.write_text(json.dumps([self.entry]))
        common=["--checkpoint",str(ck),"--manifest",str(manifest),"--data-root",str(self.root)]
        calibration=script("calibrate_boundary")
        with patch.object(sys,"argv",["calibrate",*common,"--output",str(self.root/"selected.pt")]), \
             patch.object(calibration,"observe",wraps=observe) as cal_seen, \
             patch.object(calibration,"step",wraps=step) as cal_decisions:
            calibration.main()
        np.testing.assert_allclose([call.args[-1] for call in cal_seen.call_args_list],ep.times[grid[grid<=32]])
        np.testing.assert_allclose([call.args[5] for call in cal_decisions.call_args_list],clock)
        np.testing.assert_allclose([call.kwargs["decision_time"] for call in cal_decisions.call_args_list],ep.times[queries])
        self.assertEqual([bool(call.kwargs["force_entry"]) for call in cal_decisions.call_args_list],switches)

        exporter=script("export_event_embeddings");events=self.root/"entries.json";out=self.root/"events.npz"
        argv=["export",*common,"--output",str(out),"--entries",str(events)]
        annotations=[dict(trajectory="demo",index=i) for i in (0,2,3,16)]
        events.write_text(json.dumps(annotations))
        memory_lengths=[]
        encode=TempoLAMCore.encode_context
        def record_context(model,states,memory,language):
            memory_lengths.append(memory.shape[1])
            return encode(model,states,memory,language)
        with patch.object(sys,"argv",argv),patch.object(TempoLAMCore,"encode_context",record_context):
            exporter.main()
        self.assertEqual(memory_lengths,[0,1,2,3])
        self.assertEqual(json.loads(Path(str(out)+".metadata.json").read_text()),annotations)
        with np.load(out) as z:np.testing.assert_allclose(z["dino"][:,0],[0,1,1,9])

    def test_completed_chunk_allows_switch_without_duplicate_observation(self):
        core=TempoLAMCore(ModelConfig(visual_dim=1,proprio_dim=1,action_dim=1,language_dim=2,token_dim=4))
        state=RuntimeState()
        inputs=(torch.ones(1),torch.ones(1),torch.ones(2),.1)
        first,state=step(core,state,*inputs,force_entry=True)
        second,state=step(core,state,*inputs,force_entry=True)
        self.assertFalse(first["switched"])
        self.assertTrue(second["switched"])
        self.assertEqual(len(state.states),1)
        self.assertIs(state.memory[0],first["held_z"])

    def test_off_grid_switch_starts_new_commands_at_actual_replan(self):
        core=TempoLAMCore(ModelConfig(visual_dim=1,proprio_dim=1,action_dim=1,language_dim=2,token_dim=4))
        state=RuntimeState()
        inputs=(torch.zeros(1),torch.zeros(1),torch.ones(2))
        step(core,state,*inputs,0.,decision_time=0.)
        step(core,state,*inputs,.10,force_entry=True,decision_time=.15)
        self.assertEqual(state.last_time,.10)
        self.assertEqual(state.entry_time,.15)
        commands=[(.10,.15,torch.tensor([10.])),(.15,.20,torch.tensor([1.]))]
        mapper_inputs=[]
        handle=core.atm_mapper.register_forward_pre_hook(lambda module,args:mapper_inputs.append(args[0].detach()))
        try:
            step(core,state,*inputs,.20,commands,force_entry=False,decision_time=.20)
        finally:
            handle.remove()
        torch.testing.assert_close(mapper_inputs[0][-2:],torch.ones(2))
        with self.assertRaisesRegex(ValueError,"Decision time"):
            step(core,state,*inputs,.20,decision_time=.19)

    def test_assembler_writes_observation_index_without_dropping_rows(self):
        assemble=script("assemble_episode")
        n=17
        np.savez(self.root/"visual.npz",visual=np.zeros((n,1536),"f"),boundaries=[0,n-1])
        telemetry=self.root/"telemetry.npz";language=self.root/"language.npy";out=self.root/"assembled.npz"
        times=np.arange(n)/20.;commands=np.repeat(((-1.)**np.arange(n))[:,None],60,axis=1)
        def write_telemetry(queries):
            np.savez(telemetry,timestamps=times,proprio=np.zeros((n,60),"f"),raw_commands=commands,query_indices=queries)
        write_telemetry([0,7]);np.save(language,np.zeros(2560,"f"))
        processor=SimpleNamespace(action_config={"robot":{"mean":np.zeros(60),"std":np.ones(60)}})
        transformers=SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=lambda *a,**kw:processor))
        argv=["assemble","--visual",str(self.root/"visual.npz"),"--telemetry",str(telemetry),"--language",str(language),
              "--robot-type","robot","--instruction","example","--xr1-checkpoint","mock","--observation-stride","2",
              "--output",str(out)]
        with patch.dict(sys.modules,transformers=transformers),patch.object(sys,"argv",argv):
            assemble.main()
            with np.load(out) as z:
                np.testing.assert_array_equal(z["observation_indices"],np.arange(0,n,2))
                np.testing.assert_array_equal(z["timestamps"],times)
                np.testing.assert_array_equal(z["commands"],commands)
            write_telemetry([0,n])
            with self.assertRaisesRegex(ValueError,"Queries"):assemble.main()
            with np.load(out) as z:np.testing.assert_array_equal(z["query_indices"],[0,7])


if __name__=="__main__":unittest.main()
