"""Differentiable native XR-1 adapter; no copied upstream model code."""
from contextlib import contextmanager, nullcontext
import inspect, threading
import torch
from torch import nn

class XR1Bridge(nn.Module):
    def __init__(self,model,finetune=False):
        super().__init__();self.model=model;self.finetune=finetune;self._lock=threading.Lock()
        for name in ("vlm","state_projector","action_projector","dit_forward","rotary_emb"):
            if not hasattr(model,name):raise TypeError("Unsupported XR-1 API: missing "+name)
        if finetune:
            # AdamW must retain small updates even when CUDA forward operations use BF16.
            model.float()
        model.requires_grad_(finetune);model.eval()

    def train(self,mode=True):
        super().train(mode);self.model.eval()
        # eval mode suppresses upstream auxiliary choice heads, not autograd.
        return self

    @contextmanager
    def action_condition(self,residual):
        if not self._lock.acquire(blocking=False):raise RuntimeError("Use one bridge per concurrent worker")
        handle=None
        try:
            if residual is not None:
                def add(module,args,out):
                    r=residual.to(device=out.device,dtype=out.dtype)
                    if r.ndim==1:r=r[None]
                    if r.shape!=(out.shape[0],out.shape[-1]):raise ValueError("Residual/token shape mismatch")
                    return out+r[:,None]
                handle=self.model.action_projector.register_forward_hook(add)
            yield
        finally:
            if handle is not None:handle.remove()
            self._lock.release()

    def prepare(self,vlm_inputs,state,action_mask,event_residual=None):
        """Native tokenized inputs, normalized padded state[B,S,D], valid mask[B,H,D]."""
        m=self.model
        with nullcontext() if self.finetune else torch.no_grad():
            newer="prefix_length" in inspect.signature(m.dit_forward).parameters
            extra={"skip_logits":True} if newer else {}
            outputs=m.vlm(**dict(vlm_inputs),use_cache=True,**extra)
        b,h,_=action_mask.shape;s=state.shape[1];q=1+s+h
        positions=torch.arange(q,device=state.device)[None,None].repeat(3,b,1)
        positions=positions+outputs.position_ids.max(-1).values[...,None]+1
        newer="prefix_length" in inspect.signature(m.dit_forward).parameters
        if newer:positions[:,:,-h:]+=10
        rope=m.rotary_emb(state,positions)
        cache=outputs.attention_mask[:,None,:].expand(-1,q,-1)
        causal=torch.tril(torch.ones(b,q,q,device=state.device))
        mask=torch.cat([cache,causal],-1)[:,None].bool()
        state_embed=m.state_projector(state)
        if event_residual is not None:
            er=event_residual.to(state_embed)
            if er.ndim==1:er=er[None]
            state_embed=state_embed+er[:,None]
        return dict(action_mask=action_mask,state_embed=state_embed,position_embeds=rope,
                    past_key_values=list(outputs.past_key_values),attn_mask=mask)

    def velocity(self,noisy,time,context,tempo_residual=None):
        kwargs=dict(context);sig=inspect.signature(self.model.dit_forward).parameters
        kwargs["timestep" if "timestep" in sig else "t"]=time
        if "prefix_length" in sig:kwargs["prefix_length"]=0
        with self.action_condition(tempo_residual):
            return self.model.dit_forward(noisy_action=noisy,**kwargs)

    def native_batch(self,batch):
        parameter=next(self.model.parameters())
        def move(value):
            if torch.is_tensor(value):return value.to(device=parameter.device,dtype=parameter.dtype if value.is_floating_point() else value.dtype)
            if isinstance(value,dict):return {k:move(v) for k,v in value.items()}
            if isinstance(value,list):return [move(v) for v in value]
            if isinstance(value,tuple):return tuple(move(v) for v in value)
            return value
        return move(batch)

    def loss(self,batch,event_residual=None,tempo_residual=None,noise=None,time=None):
        batch=self.native_batch(batch)
        action=batch["action"];mask=batch["action_mask"].bool()
        if not action.is_floating_point():
            raise ValueError("Normalized action targets must be floating point; rebuild the native batch cache")
        precision=(torch.autocast("cuda",dtype=torch.bfloat16) if self.finetune and action.is_cuda
                   else nullcontext())
        with precision:
            context=self.prepare(batch["vlm_inputs"],batch["state"],mask,event_residual)
            noise=torch.randn_like(action) if noise is None else noise
            if time is None:
                time=.999*(1-torch.distributions.Beta(1.5,1.).sample((action.shape[0],)).to(action))
            time=time.reshape(-1,1,1).to(action)
            pred=self.velocity((1-time)*noise+time*action,time,context,tempo_residual)
        valid=mask & batch.get("loss_mask",mask).bool().expand_as(mask)
        if not valid.any():raise ValueError("No valid action entries")
        return .5*(pred.float()-(action-noise).float()).square()[valid].mean()

    @torch.no_grad()
    def predict(self,batch,event_residual=None,tempo_residual=None,steps=5,noise=None):
        if steps<1:raise ValueError("Positive Euler steps required")
        batch=self.native_batch(batch)
        context=self.prepare(batch["vlm_inputs"],batch["state"],batch["action_mask"],event_residual)
        state_tokens=context["state_embed"]
        x=(torch.randn(batch["action_mask"].shape,device=state_tokens.device,dtype=state_tokens.dtype)
           if noise is None else noise.to(state_tokens).clone())
        for j in range(steps):
            time=x.new_full((x.shape[0],1,1),j/steps)
            x=x+self.velocity(x,time,context,tempo_residual)/steps
        return x

def load_native(checkpoint,device="cuda",factory=None,finetune=False):
    """Upstream XR1 package must be installed; factory can override upstream model config."""
    from pathlib import Path
    if factory is None:
        from transformers import AutoModel
        dtype=torch.bfloat16 if str(device).startswith("cuda") and not finetune else torch.float32
        model=AutoModel.from_pretrained(checkpoint,trust_remote_code=True,torch_dtype=dtype)
        return XR1Bridge(model.to(device),finetune=finetune)
    model=factory()
    path=Path(checkpoint)
    if path.is_dir():
        files=sorted(path.glob("*.safetensors"))
        if not files:raise FileNotFoundError("Checkpoint directory requires safetensors shards")
        from safetensors.torch import load_file
        state={}
        for f in files:
            part=load_file(str(f));overlap=set(state)&set(part)
            if overlap:raise ValueError("Duplicate checkpoint keys")
            state.update(part)
    else:
        state=torch.load(path,map_location="cpu",weights_only=True)
        state=state.get("state_dict",state)
    model.load_state_dict(state,strict=True)
    return XR1Bridge(model.to(device),finetune=finetune)
