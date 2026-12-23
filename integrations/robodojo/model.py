"""TempoLAM policy plugin reusing official XR-1 embodiment conversions.

The upstream policy supplies its own model loading, image extraction, coordinate
conversions and normalization. Its copyright and licenses remain upstream.
"""
from collections import deque
import numpy as np
import torch
from PIL import Image
from XPolicyLab.policy.Xiaomi_Robotics_1.model import Model as NativeModel, _extract_image
from tempolam.policy import load_policy_components,instruction_vector
from tempolam.robodojo import NativeTrajectoryReader,issued_command_history
from tempolam.robodojo_attention import native_attention
from tempolam.runtime import RuntimeState,observe,step
from tempolam.xr1 import XR1Bridge
from tempolam.preprocessing import DINOFeatures

class Model(NativeModel):
    def __init__(self,model_cfg):
        self.tempo_control_hz=float(model_cfg.get("control_hz",25.))
        if self.tempo_control_hz!=25.:raise ValueError("RoboDojo protocol uses 25 Hz")
        from XPolicyLab.policy.Xiaomi_Robotics_1.model import _add_xr1_to_path
        _add_xr1_to_path()
        with native_attention():
            super().__init__(model_cfg)
        self.tempo_variant=model_cfg.get("variant","full")
        self.tempo_core,self.tempo_statistics,self.tempo_threshold,self.tempo_instruction_cache=load_policy_components(model_cfg,self.model,self.device)
        if self.tempo_core is not None:
            self.tempo_dino=DINOFeatures(model_cfg["dinov2_source"],model_cfg["dinov2_weights"],self.device)
        self.tempo_bridge=XR1Bridge(self.model)
        self.reset()
    def reset(self):
        super().reset();self.tempo_state=RuntimeState();self.tempo_frames=deque(maxlen=8)
        self.tempo_commands=[];self.tempo_steps=0;self.tempo_time=None;self.tempo_language=None;self.tempo_raw_actions=None
    @torch.no_grad()
    def update_obs(self,obs):
        now=self.tempo_steps/self.tempo_control_hz
        if self.tempo_time==now:return
        self.tempo_time=now;encoded=self._encode_observation(obs);self.tempo_frames.append(encoded)
        self._encoded_obs_list=[encoded]
        if self.tempo_core is None:return
        image=_extract_image(obs,["cam_head","cam_high","head_camera"])
        self.tempo_visual=self.tempo_dino([Image.fromarray(image)])[0].float()
        raw=encoded["state"][0,-1].to(self.device).float()
        self.tempo_proprio=(raw-raw.new_tensor(self.tempo_statistics["proprio_mean"]))/raw.new_tensor(self.tempo_statistics["proprio_std"])
        if self.tempo_core.has_ece and self.tempo_language is None:
            self.tempo_language=instruction_vector(self.tempo_instruction_cache,self.model,self.processor.tokenizer,self._get_instruction(obs),self.device)
        observe(self.tempo_core,self.tempo_state,self.tempo_visual,self.tempo_proprio,now)
    @torch.no_grad()
    def get_action(self,**kwargs):
        frames=list(self.tempo_frames)
        history=[frames[max(0,len(frames)-1-offset)] for offset in NativeTrajectoryReader.HISTORY_OFFSETS]
        current=history[-1];content=[]
        # Native messages contain the three labeled images in a stable order.
        native_content=current["messages"][0]["content"]
        for i,item in enumerate(native_content):
            if item.get("type")=="image":
                content.append({"type":"video","video":[e["messages"][0]["content"][i]["image"] for e in history]})
            else:content.append(item)
        messages=[dict(current["messages"][0],content=content),current["messages"][1]]
        encoded=dict(current,messages=messages,state=torch.cat([e["state"] for e in history],dim=1))
        batch=self._build_batch([encoded]);batch={k:v.to(self.device) if torch.is_tensor(v) else v for k,v in batch.items()}
        state=batch.pop("state");valid=self._state_valid[0];norm=torch.zeros_like(state)
        norm[...,valid]=(2*(state[...,valid]-self.q01[...,valid])/(self.q99[...,valid]-self.q01[...,valid]+self._action_eps)-1).clamp(-1,1)
        mask=self.action_mask[None];action=torch.zeros((1,*self.action_shape),device=self.device,dtype=torch.bfloat16)
        native=dict(vlm_inputs=batch,state=norm,action_mask=mask,action=action)
        er=tr=None
        if self.tempo_core is not None:
            o,self.tempo_state=step(self.tempo_core,self.tempo_state,self.tempo_visual,self.tempo_proprio,self.tempo_language,self.tempo_time,self.tempo_commands,self.tempo_threshold)
            er=o["event_residual"];tr=o["tempo_residual"]
        normalized=self.tempo_bridge.predict(native,er,tr,steps=5)*mask
        raw=self._denormalize_action(normalized,self.mean,self.std)*mask
        self.tempo_raw_actions=normalized[0].float()
        return self._actions_to_xpl_format(raw[0].float().cpu().numpy(),current["current_state"])
    def record_executed(self,index):
        if self.tempo_raw_actions is None:raise RuntimeError("No dispatched action chunk")
        start=self.tempo_steps/self.tempo_control_hz;self.tempo_steps+=1;end=self.tempo_steps/self.tempo_control_hz
        if self.tempo_core is not None and self.tempo_core.has_atm:
            issued=issued_command_history(self.tempo_raw_actions[index])
            self.tempo_commands.append((start,end,issued))
            self.tempo_commands=[x for x in self.tempo_commands if x[1]>end-.5]
