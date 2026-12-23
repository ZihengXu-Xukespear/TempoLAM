"""Exact XPolicyLab RoboDojo <-> XR-1 training/evaluation adapters."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch

EXPECTED_NATIVE_TOKEN_IDS = (151669, 151670, 151671, 151730)
NATIVE_TOKEN_STRINGS = ("<score>", "<state>", "<a_0>", "<a_59>")


def issued_command_history(normalized):
    """Retain the arm and gripper fields that XPolicyLab actually dispatches."""
    if normalized.shape[-1] != 60:
        raise ValueError("RoboDojo uses the native 60-coordinate action layout")
    history = torch.zeros_like(normalized) if torch.is_tensor(normalized) else np.zeros_like(normalized)
    history[..., :7] = normalized[..., :7]
    history[..., 8:15] = normalized[..., 8:15]
    return history


def verify_native_token_ids(tokenizer):
    """Fail early when the processor vocabulary differs from native XR-1."""
    actual = tuple(int(x) for x in tokenizer.convert_tokens_to_ids(list(NATIVE_TOKEN_STRINGS)))
    if actual != EXPECTED_NATIVE_TOKEN_IDS:
        raise ValueError(
            f"processor special-token IDs {actual} do not match native XR-1 "
            f"{EXPECTED_NATIVE_TOKEN_IDS}; use the matching checkpoint processor"
        )


def _install_xr1(policy_root):
    root=Path(policy_root).resolve(); xr1=root/"xiaomi_robotics_1"/"xr1"
    if not xr1.is_dir(): raise FileNotFoundError(f"XR-1 source tree not found: {xr1}")
    if str(xr1) not in sys.path: sys.path.insert(0,str(xr1))
    return xr1


def load_robodojo_bridge(checkpoint,device="cuda:0",finetune=False,policy_root=None):
    """Load with the official checkpoint loader, then wrap the native DiT."""
    if policy_root is None: raise ValueError("policy_root must point to the installed XPolicyLab Xiaomi_Robotics_1 policy")
    _install_xr1(policy_root)
    from mibot.server.deploy import load_model
    from .xr1 import XR1Bridge
    from .robodojo_attention import native_attention
    with native_attention():
        _,model=load_model(str(checkpoint),str(device))
    return XR1Bridge(model.to(device),finetune=finetune)


class NativeTrajectoryReader:
    """Convert one official XR-1 JSON trajectory to native targets and causal batches."""
    HISTORY_OFFSETS=(6,4,2,0)
    CONTROL_HZ=25.0

    def __init__(self,checkpoint,processor_path,policy_root):
        _install_xr1(policy_root)
        from mmengine.config import Config
        from mibot.utils.io import validate_stats,validate_quantiles,normalize_action_parts,compose_action,compose_state,build_action_mask,normalize_quantile,rotm2aa_batch,resize_image
        from mibot.data.datasets.json_dataset import JsonDataset
        cfg=Config.fromfile(str(Path(checkpoint)/"config.py"));data=cfg.data.params.train_datasets
        self.horizon=int(data.get("action_length",cfg.data.params.get("action_length",30)))
        self.mean,self.std=validate_stats(data.mean,data.std,self.horizon);self.q01,self.q99=validate_quantiles(data.q01,data.q99)
        self.ops=dict(normalize_action_parts=normalize_action_parts,compose_action=compose_action,compose_state=compose_state,build_action_mask=build_action_mask,normalize_quantile=normalize_quantile,rotm2aa_batch=rotm2aa_batch,resize_image=resize_image)
        self.dataset=JsonDataset.__new__(JsonDataset);self.dataset.action_length=self.horizon;self.dataset.mean=self.mean;self.dataset.std=self.std;self.dataset.q01=self.q01;self.dataset.q99=self.q99
        from transformers import AutoProcessor
        special={"score":"<score>","state":"<state>"};special.update({f"a_{i}":f"<a_{i}>" for i in range(60)})
        self.processor=AutoProcessor.from_pretrained(processor_path,use_fast=True,extra_special_tokens=special);self.processor.tokenizer.padding_side="right"
        verify_native_token_ids(self.processor.tokenizer)
        self.image_factor=32;self.image_max_pixels=160000

    @staticmethod
    def _frame(traj,key,index):
        value=traj
        for part in key.split("."):value=value[part]
        return np.asarray(value[index],dtype=np.float32)

    @staticmethod
    def _future(traj,key,index,steps):
        value=traj
        for part in key.split("."):value=value[part]
        return np.asarray(value[index:index+steps],dtype=np.float32)

    def _pad(self,value,valid_steps):
        value=np.asarray(value,dtype=np.float32)
        if valid_steps>=self.horizon:return value[:self.horizon]
        if valid_steps<1:raise ValueError("query must precede a valid future action")
        return np.concatenate([value,np.repeat(value[-1:],self.horizon-valid_steps,axis=0)],axis=0)

    def _delta(self,traj,current_key,target_key,index,steps):
        return self._pad(self._future(traj,target_key,index,steps)-self._frame(traj,current_key,index),steps)

    def _arm_action(self,traj,arm,index,steps):
        rot=self._frame(traj,f"proprios.{arm}_ee_rotm",index).reshape(3,3);pos=self._frame(traj,f"proprios.{arm}_ee_pos",index)
        target_pos=self._future(traj,f"actions.{arm}_ee_pos",index,steps);target_rot=self._future(traj,f"actions.{arm}_ee_rotm",index,steps).reshape(-1,3,3)
        return (self._pad((rot.T@(target_pos-pos).T).T,steps),self._pad(self.ops["rotm2aa_batch"](rot.T@target_rot),steps),self._delta(traj,f"proprios.{arm}_gripper_pos",f"actions.{arm}_gripper_pos",index,steps))

    def _state(self,traj,index):
        return self.ops["compose_state"](left_gripper=self._frame(traj,"proprios.left_gripper_pos",index),left_joint=self._frame(traj,"proprios.left_arm_joint",index),right_gripper=self._frame(traj,"proprios.right_gripper_pos",index),right_joint=self._frame(traj,"proprios.right_arm_joint",index))

    def targets(self,traj,index,steps=None):
        n=int(traj["num_frames"]);index=int(index)
        if index<0 or index>=n-1:raise IndexError("query index must precede a following frame")
        valid=min(self.horizon,n-index-1) if steps is None else min(int(steps),self.horizon,n-index-1)
        if valid<1:raise ValueError("query has no valid future action")
        parts=(*self._arm_action(traj,"left",index,valid),*self._arm_action(traj,"right",index,valid),self._delta(traj,"proprios.waist_pos","actions.waist_pos",index,valid),self._pad(self._future(traj,"actions.base_vel",index,valid),valid))
        normalized=self.ops["normalize_action_parts"](parts,self.mean,self.std);action=self.ops["compose_action"](*normalized,action_length=self.horizon)
        temporal=np.zeros(self.horizon,dtype=np.int32);temporal[:valid]=1;mask=self.ops["build_action_mask"](self.horizon,temporal)
        hist=[]
        for offset in self.HISTORY_OFFSETS:
            raw_state=np.asarray(self._state(traj,max(0,index-offset)),dtype=np.float32)
            if raw_state.shape!=(1,60):raise ValueError(f"native raw state must have shape (1,60), got {raw_state.shape}")
            normalized=np.asarray(self.ops["normalize_quantile"](raw_state,self.q01,self.q99),dtype=np.float32)
            if normalized.shape!=(1,60):raise ValueError(f"normalized state must have shape (1,60), got {normalized.shape}")
            hist.append(normalized[0])
        state_history=np.stack(hist)
        if state_history.shape!=(4,60):raise ValueError(f"normalized state history must be [4,60], got {state_history.shape}")
        return {"state_raw":self._state(traj,index)[0].reshape(60),"state_history":state_history,"action":action,"action_mask":mask,"loss_mask":mask.copy(),"valid_steps":valid}

    def executed_commands(self,traj,queries):
        """Yield (start_s,end_s,normalized_action[60]) for actual chunks."""
        q=sorted(set(int(i) for i in queries));n=int(traj["num_frames"]);out=[]
        if any(i<0 or i>=n-1 for i in q):raise ValueError("query indices must precede a following frame")
        for qi,start0 in enumerate(q):
            stop=q[qi+1] if qi+1<len(q) else n-1;start=start0
            while start<stop:
                count=min(self.horizon,stop-start);target=self.targets(traj,start,count)
                issued=issued_command_history(target["action"][:count])
                for j in range(count):out.append(((start+j)/self.CONTROL_HZ,(start+j+1)/self.CONTROL_HZ,issued[j]))
                start+=count
        return out

    def batch(self,traj,index,instruction,image_keys,cameras,device="cpu"):
        """Build 4-frame temporal video for each of the three official camera views."""
        if len(image_keys)!=3 or len(set(image_keys))!=3:raise ValueError("XR-1 expects exactly three cameras")
        from PIL import Image
        index=int(index);frames=[max(0,index-o) for o in self.HISTORY_OFFSETS]
        labels=("# Ego View", "# Left-Wrist View", "# Right-Wrist View")
        content=[{"type":"text","text":"The following observations are from:"}]
        for label,key in zip(labels,image_keys):
            if key not in cameras:raise KeyError(f"missing camera stream {key}")
            stream=cameras[key]
            if len(stream)<int(traj["num_frames"]):raise ValueError(f"camera stream {key} shorter than trajectory")
            ims=[]
            for fi in frames:
                im=stream[fi]
                if not isinstance(im,Image.Image):im=Image.fromarray(np.asarray(im,dtype=np.uint8))
                ims.append(self.ops["resize_image"](im.convert("RGB"),factor=self.image_factor,max_pixels=self.image_max_pixels))
            content.extend([{"type":"text","text":label},{"type":"video","video":ims}])
        content.append({"type":"text","text":"\nGenerate robot actions for the task:\n"+str(instruction)+" /no_cot"})
        messages=[{"role":"user","content":content},{"role":"assistant","content":[{"type":"text","text":"<cot></cot>"}]}]
        target=self.targets(traj,index)
        payload=dict(self.processor.apply_chat_template(messages,tokenize=True,return_dict=True,return_tensors="pt",do_resize=False))
        tensors={k:v.to(device) if torch.is_tensor(v) else v for k,v in payload.items()}
        return {"vlm_inputs":tensors,"state":torch.as_tensor(target["state_history"][None],device=device,dtype=torch.float32),"action":torch.as_tensor(target["action"][None],device=device,dtype=torch.float32),"action_mask":torch.as_tensor(target["action_mask"][None],device=device,dtype=torch.bool),"loss_mask":torch.as_tensor(target["loss_mask"][None],device=device,dtype=torch.bool)}
