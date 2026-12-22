"""Online policy with external assets and native processor normalization."""
from collections import deque
from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image
from .models import ModelConfig,TempoLAMCore
from .runtime import RuntimeState,observe,step
from .xr1 import load_native
from .native_inputs import native_messages
from .preprocessing import DINOFeatures,pooled_instruction,action_statistics

def instruction_cache(source, dimension):
    if source is None:
        return None
    base=Path.cwd()
    if isinstance(source,(str,Path)):
        path=Path(source)
        source=json.loads(path.read_text(encoding="utf-8"))
        base=path.parent
    if not isinstance(source,dict) or not source:
        raise ValueError("instruction_embeddings must map instruction text to training features")
    cached={}
    for instruction,value in source.items():
        if isinstance(value,str):
            value=np.load(base/value,allow_pickle=False)
        vector=torch.as_tensor(value,dtype=torch.float32)
        if vector.shape!=(dimension,) or not torch.isfinite(vector).all():
            raise ValueError(f"Invalid cached instruction embedding for {instruction!r}")
        cached[instruction]=vector
    return cached

def instruction_vector(cache, model, tokenizer, text, device):
    if cache is None:
        return pooled_instruction(model,tokenizer,text,device)[0].float()
    if text not in cache:
        raise ValueError(f"No training-source embedding for instruction {text!r}")
    return cache[text].to(device)

def load_policy_components(config, native_model, device):
    """Load a training checkpoint into its deployment architecture on the CPU first."""
    variant = config.get("variant", "full")
    if variant == "native":
        path = config.get("tempolam_checkpoint")
        alias = config.get("finetuned_checkpoint")
        if path and alias and Path(path).resolve() != Path(alias).resolve():
            raise ValueError("Conflicting native fine-tuning checkpoint paths")
        path = path or alias
        if path:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            if checkpoint.get("variant") != "native" or "backbone" not in checkpoint:
                raise ValueError("finetuned_checkpoint must contain the fine-tuned native backbone")
            native_model.load_state_dict(checkpoint["backbone"], strict=True)
        return None, None, None, None
    from .baselines import PoolingECE, GRUECE
    checkpoint = torch.load(config["tempolam_checkpoint"], map_location="cpu", weights_only=False)
    if checkpoint.get("variant", variant) != variant:
        raise ValueError("Requested variant differs from the trained checkpoint")
    cls = {"TempoLAMCore": TempoLAMCore, "PoolingECE": PoolingECE,
           "GRUECE": GRUECE}[checkpoint.get("encoder", "TempoLAMCore")]
    core = cls(ModelConfig(**checkpoint["config"]), variant).for_inference()
    core.load_state_dict(checkpoint["core"], strict=True)
    cache = instruction_cache(config.get("instruction_embeddings"),core.config.language_dim) if core.has_ece else None
    if "backbone" in checkpoint:
        if core.has_ece and cache is None:
            raise ValueError("Fine-tuned ECE deployment requires instruction_embeddings from the training feature source")
        native_model.load_state_dict(checkpoint["backbone"], strict=True)
    return core.to(device), checkpoint["statistics"], checkpoint["threshold"], cache

class OnlinePolicy:
    def __init__(self,config):
        from transformers import AutoProcessor
        self.config=config;self.device=config.get("device","cuda")
        self.bridge=load_native(config["xr1_checkpoint"],self.device)
        self.processor=AutoProcessor.from_pretrained(config["xr1_checkpoint"],trust_remote_code=True,use_fast=False)
        self.variant=config.get("variant","full")
        self.core,self.statistics,self.threshold,self.instruction_cache=load_policy_components(config,self.bridge.model,self.device)
        self.dino=None
        if self.core is not None:
            self.dino=DINOFeatures(config["dinov2_source"],config["dinov2_weights"],self.device)
        self.camera_keys=config["camera_keys"]
        if len(self.camera_keys)!=3:raise ValueError("Paper configuration requires three cameras")
        self.reset()
    def reset(self):
        self.state=RuntimeState();self.frames=deque(maxlen=8);self.commands=[];self.language=None;self.latest_time=None;self.executed_until=None
    @torch.no_grad()
    def observe(self,observation,time):
        if self.latest_time is not None and time<=self.latest_time:return
        self.latest_time=float(time);self.frames.append(observation)
        if self.core is None:return
        if self.core.has_ece and self.language is None:
            self.language=instruction_vector(self.instruction_cache,self.bridge.model,self.processor.tokenizer,observation["instruction"],self.device)
        self.visual=self.dino([Image.fromarray(observation["images"][self.config["primary_view"]])])[0].float()
        raw=torch.as_tensor(observation["state"],device=self.device,dtype=torch.float32)
        self.proprio=(raw-torch.as_tensor(self.statistics["proprio_mean"],device=self.device))/torch.as_tensor(self.statistics["proprio_std"],device=self.device)
        observe(self.core,self.state,self.visual,self.proprio,time)
    def native_batch(self):
        history=list(self.frames)[-4:]
        history=[history[0]]*(4-len(history))+history
        videos={key:[o["images"][key] for o in history] for key in self.camera_keys}
        messages=native_messages(videos,history[-1]["instruction"],self.config["robot_type"])
        states=np.stack([o["state"] for o in history])[None]
        data=dict(self.processor.apply_chat_template(messages,tokenize=True,return_dict=True,return_tensors="pt",do_resize=False,state=states,robot_type=self.config["robot_type"]))
        data={k:v.to(self.device) if torch.is_tensor(v) else v for k,v in data.items()}
        state=data.pop("state");mask=data.pop("action_mask")[:,:self.config["horizon"]]
        return dict(vlm_inputs=data,state=state,action_mask=mask,action=torch.zeros_like(mask,dtype=torch.float32))
    @torch.no_grad()
    def act(self):
        batch=self.native_batch();er=tr=None
        if self.core is not None:
            executed_until=getattr(self,"executed_until",None)
            decision_time=max(self.latest_time,executed_until if executed_until is not None else self.latest_time)
            o,self.state=step(self.core,self.state,self.visual,self.proprio,self.language,self.latest_time,self.commands,self.threshold,
                              decision_time=decision_time)
            er=o["event_residual"];tr=o["tempo_residual"]
            if self.core.has_atm:
                cutoff=self.latest_time-self.core.config.command_window
                self.commands=[command for command in self.commands if command[1]>cutoff]
        result=self.bridge.predict(batch,er,tr,steps=5)
        return self.processor.decode_action(result,robot_type=self.config["robot_type"])[0].float().cpu().numpy()
    def record_executed(self,raw,start,end):
        self.executed_until=float(end)
        if self.core is None or not self.core.has_atm:
            return
        if not hasattr(self,"_command_statistics"):
            cfg=self.processor.action_config[self.config["robot_type"]]
            self._command_statistics=tuple(torch.as_tensor(x,device=self.device)
                                           for x in action_statistics(cfg))
        mean,std=self._command_statistics
        value=torch.as_tensor(raw,device=self.device,dtype=torch.float32)
        if value.ndim != 1 or not 0 < len(value) <= self.core.config.action_dim:
            raise ValueError("Expected one executed command in the native coordinate order")
        n = len(value)
        if mean.numel() < n or std.numel() < n:
            raise ValueError("Missing native normalization statistics for executed coordinates")
        if not torch.isfinite(value).all():
            raise ValueError("Executed commands must be finite")
        norm=value.new_zeros(self.core.config.action_dim)
        valid=std[:n]>1e-5
        norm[:n]=torch.where(valid,(value-mean[:n])/std[:n].clamp_min(1e-5),0.)
        self.commands.append((float(start),float(end),norm))


class ProfileReplay:
    """Restore prior chunk decisions outside the timed call, then run one chunk."""
    def __init__(self, policy, samples):
        if not samples:
            raise ValueError("No profiling samples")
        self.policy=policy
        self.samples=samples
        self.cursor=0
        self.pending=None

    def _consume(self, kind, item):
        if kind == "command":
            self.policy.record_executed(item["action"],item["start"],item["end"])
        elif kind == "observation":
            images={}
            for camera,path in item["images"].items():
                with Image.open(path) as image:
                    images[camera]=np.asarray(image.convert("RGB"))
            self.policy.observe(dict(images=images,state=np.asarray(item["state"],np.float32),
                                     instruction=item["instruction"]),float(item["timestamp"]))
        else:
            self.policy.act()

    def prepare(self):
        sample=self.samples[self.cursor%len(self.samples)]
        self.cursor+=1
        self.policy.reset()
        observations=sample["observations"]
        if not observations:
            raise ValueError("Profiling needs a recorded observation prefix")
        times=[float(frame["timestamp"]) for frame in observations]
        commands=sample.get("executed_commands",[])
        replans=[float(t) for t in sample.get("prior_replan_timestamps",[])]
        if commands and not replans:
            raise ValueError("Provide prior_replan_timestamps with recorded executed commands")
        if any(b <= a for a,b in zip(times,times[1:])) or any(b <= a for a,b in zip(replans,replans[1:])):
            raise ValueError("Recorded observation and replan timestamps must increase")
        decision_time=float(sample.get("decision_timestamp",times[-1]))
        if times[-1]>decision_time or any(t<times[0] or t>=decision_time for t in replans):
            raise ValueError("Prior replans must follow the first observation and precede the measured decision")
        if any(not replans or float(c["start"]) < replans[0] or
               not float(c["start"]) < float(c["end"]) <= decision_time for c in commands):
            raise ValueError("Commands must be completed intervals issued after a recorded prior decision")
        # At equal times, register the completed command, ingest the observation, then replan.
        events=[(float(c["end"]),0,"command",c) for c in commands]
        events.extend((t,1,"observation",frame) for t,frame in zip(times,observations))
        events.extend((t,2,"replan",None) for t in replans)
        events.sort(key=lambda row:row[:2])
        self.pending=[]
        for time,_,kind,item in events:
            if replans and time <= replans[-1]:
                self._consume(kind,item)
            else:
                self.pending.append((kind,item))

    def __call__(self):
        if self.pending is None:
            self.prepare()
        for kind,item in self.pending:
            self._consume(kind,item)
        self.pending=None
        return self.policy.act()


def profile_replay_factory(config):
    """Samples start at episode reset and record observations, issued commands and prior replan times."""
    samples=json.loads(Path(config["profile_samples"]).read_text())
    return ProfileReplay(OnlinePolicy(config),samples)
