import unittest
from types import SimpleNamespace

import numpy as np
import torch

from tempolam.models import ModelConfig, TempoLAMCore
from tempolam.policy import OnlinePolicy
from tempolam.runtime import RuntimeState, observe


class ExecutionTimeTests(unittest.TestCase):
    def test_new_event_excludes_commands_before_actual_entry(self):
        policy=OnlinePolicy.__new__(OnlinePolicy)
        policy.config={"robot_type":"test"}
        policy.device="cpu"
        policy.core=TempoLAMCore(ModelConfig(visual_dim=1,proprio_dim=1,action_dim=1,
                                            language_dim=2,token_dim=4)).for_inference()
        policy.state=RuntimeState()
        policy.commands=[]
        policy.latest_time=.10
        policy.threshold=1.
        policy.visual=torch.zeros(1)
        policy.proprio=torch.zeros(1)
        policy.language=torch.zeros(2)
        policy.native_batch=lambda: {}
        policy.bridge=SimpleNamespace(predict=lambda *args,**kwargs:torch.zeros(1,16,1))
        policy.processor=SimpleNamespace(action_config={"test":{"mean":[0.],"std":[1.]}},
                                         decode_action=lambda value,**kwargs:value)
        observe(policy.core,policy.state,policy.visual,policy.proprio,.10)
        policy.record_executed(np.array([10.]),.10,.15)
        policy.act()
        self.assertEqual(policy.state.entry_time,.15)
        self.assertEqual(policy.state.last_time,.10)
        self.assertEqual(policy.state.observation_time,.10)
        policy.record_executed(np.array([0.]),.15,.20)
        observe(policy.core,policy.state,policy.visual,policy.proprio,.20)
        policy.latest_time=.20
        inputs=[]
        hook=policy.core.atm_mapper.register_forward_pre_hook(lambda model,args:inputs.append(args[0].detach().clone()))
        try:
            policy.act()
        finally:
            hook.remove()
        torch.testing.assert_close(inputs[-1][-2:],torch.zeros(2))

    def test_execution_clock_is_kept_without_atm(self):
        policy=OnlinePolicy.__new__(OnlinePolicy)
        policy.core=SimpleNamespace(has_atm=False)
        policy.record_executed([1.],.10,.15)
        self.assertEqual(policy.executed_until,.15)


if __name__=="__main__":
    unittest.main()
