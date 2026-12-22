"""One causal controller state per rollout; no target endpoint enters this module."""
from dataclasses import dataclass, field, fields
import math
import torch

@dataclass
class RuntimeState:
    states: list = field(default_factory=list)
    memory: list = field(default_factory=list)
    z: object = None
    entry_h: object = None
    entry_visual: object = None
    entry_time: float = 0.0
    entry_step: int = 0
    last_visual: object = None
    last_time: object = None
    ema: object = None
    decisions: int = 0
    observation_time: object = None

    def detach_state(self):
        for f in fields(self):
            v=getattr(self,f.name)
            if torch.is_tensor(v):setattr(self,f.name,v.detach())
            elif isinstance(v,list):setattr(self,f.name,[x.detach() if torch.is_tensor(x) else x for x in v])
        return self

    def state_dict(self):return {f.name:getattr(self,f.name) for f in fields(self)}
    @classmethod
    def from_state_dict(cls,data):return cls(**data)
    def reset(self):self.__dict__.update(RuntimeState().__dict__)

def command_summary(commands, now, entry, window, dim, reference):
    """commands: (start_seconds,end_seconds,normalized_executed_vector)."""
    low=max(entry,now-window); signed=reference.new_zeros(dim); absolute=signed.clone(); duration=0.
    for start,end,a in commands:
        if end<start:raise ValueError("Negative command duration")
        # Caller must append executed commands only; future suffix is ignored.
        dt=max(0.,min(float(end),now)-max(float(start),low))
        if dt:
            a=torch.as_tensor(a,device=reference.device,dtype=reference.dtype)
            if a.shape!=(dim,):raise ValueError("Invalid normalized command shape")
            signed=signed+dt*a;absolute=absolute+dt*a.abs();duration+=dt
    if duration:signed=signed/duration;absolute=absolute/duration
    return torch.cat([signed,absolute])

def observe(core,state,visual,proprio,time):
    """Timestamp order is strict; duplicate timestamps are consolidated before processing."""
    time=float(time)
    if state.observation_time is not None and time<=state.observation_time:
        raise ValueError("Pass distinct increasing timestamps; consolidate duplicate frames first")
    if core.variant == "native":
        state.observation_time = time
        return None
    h=core.encode_states(visual,proprio)
    state.states=(state.states+[h])[-core.config.history:] if core.has_ece else [h]
    if core.has_atm and state.last_time is not None and state.z is not None:
        dt=time-state.last_time
        d=core.motion_projection(visual-state.last_visual)/dt
        rho=math.exp(-dt/core.config.kappa)
        state.ema=rho*state.ema+(1-rho)*torch.cat([d,d.abs()])
    if core.has_atm:
        state.last_visual=visual;state.last_time=time
    state.observation_time=time
    return h

def step(core,state,visual,proprio,language,time,commands=(),threshold=0.5,force_entry=None,decision_time=None):
    """Replan after an executed chunk; force_entry is a training-only replay decision.

    visual/proprio are single normalized vectors, language is one pooled vector.
    time is the latest observation timestamp. decision_time is the physical
    replan time and starts the next event's command history when committing.
    """
    decision_time=float(time) if decision_time is None else float(decision_time)
    if not math.isfinite(decision_time) or not math.isfinite(float(time)) or decision_time<float(time):
        raise ValueError("Decision time must be finite and at or after the latest observation")
    if state.observation_time is None or float(time)>state.observation_time:
        h=observe(core,state,visual,proprio,time)
    elif float(time)==state.observation_time:
        h=state.states[-1] if state.states else None
    else:raise ValueError("Noncausal replan timestamp")
    if core.variant == "native":
        state.decisions += 1
        return dict(held_z=visual.new_zeros(128), r=visual.new_zeros(64), effect=None,
                    event_residual=None, tempo_residual=None, entry=False, switched=False),state
    enabled=core.has_ece
    if enabled:
        memory=torch.stack(state.memory)[None] if state.memory else h.new_empty(1,0,128)
        c=core.encode_context(torch.stack(state.states)[None],memory,language[None])[0,-1]
    else:c=h.new_zeros(256)
    old_active=state.z is not None
    logit=core.boundary_head(torch.cat([c,state.entry_h,state.z])).squeeze(-1) if enabled and old_active else h.sum()*0
    q=logit.sigmoid()
    # Calls are separated by executed chunks, even when no new image arrived.
    eligible=enabled and old_active and state.decisions>state.entry_step
    switched=bool(eligible and (bool(force_entry) if force_entry is not None else q.detach().item()>threshold))
    entry=not old_active or switched
    if entry:
        if switched:
            state.memory=(state.memory+[state.z])[-core.config.memory:]
            memory=torch.stack(state.memory)[None]
            c=core.encode_context(torch.stack(state.states)[None],memory,language[None])[0,-1]
        state.z=core.encode_code(c) if enabled else h.new_zeros(128)
        state.entry_h=h if enabled else None
        state.entry_visual=visual if hasattr(core,"effect_decoder") else None
        state.entry_time=decision_time;state.entry_step=state.decisions
        if core.has_atm:
            state.ema=h.new_zeros(128);state.last_time=float(time);state.last_visual=visual
    if core.has_atm:
        u=command_summary(commands,float(time),state.entry_time,core.config.command_window,core.config.action_dim,h)
        r=core.atm_mapper(torch.cat([state.ema,h,state.z,u]))
        tr=core.tempo_residual(r)
    else:
        r=h.new_zeros(64);tr=None
    er=core.event_residual(state.z) if enabled else None
    state.decisions+=1
    return dict(h=h,c=c,held_z=state.z,q=q,logit=logit,r=r,event_residual=er,tempo_residual=tr,
                entry=entry,switched=switched,had_active=old_active,event_entry_time=state.entry_time,
                event_entry_step=state.entry_step,effect=core.effect_decoder(state.z) if hasattr(core,"effect_decoder") else None),state
