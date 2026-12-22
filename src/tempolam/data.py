"""Data references only. No demonstrations or learned weights are distributed."""
from pathlib import Path
import json,importlib
import numpy as np
import torch

REQUIRED=("timestamps","visual","proprio","commands","language","boundaries","query_indices")

def load_symbol(spec):
    module,name=spec.split(":",1)
    return getattr(importlib.import_module(module),name)

def load_manifest(path, *, allow_unassigned=False):
    path=Path(path);entries=json.loads(path.read_text())
    ids=[e["id"] for e in entries]
    if len(set(ids))!=len(ids):raise ValueError("Duplicate trajectory IDs")
    for e in entries:
        if e.get("split") is None and allow_unassigned:continue
        if e.get("split") not in ("train","val","test","dev"):raise ValueError("Unknown split")
    return entries

class Episode:
    def __init__(self,entry,root,device="cpu"):
        self.meta=entry;self.root=Path(root)
        with np.load(self.root/entry["features"],allow_pickle=False) as z:
            for key in REQUIRED:
                if key not in z:raise ValueError("Missing episode array: "+key)
            arrays={k:z[k] for k in z.files}
        t=arrays["timestamps"];n=len(t)
        if n<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError("Strictly increasing finite timestamps required")
        for k in ("visual","proprio","commands"):
            if len(arrays[k])!=n or not np.isfinite(arrays[k]).all():raise ValueError("Malformed "+k)
        q_raw=arrays["query_indices"]
        if (q_raw.ndim!=1 or q_raw.dtype.kind not in "iuf" or not np.isfinite(q_raw).all()
                or np.any(q_raw!=np.floor(q_raw))):
            raise ValueError("query_indices must contain integer control-row indices")
        b=arrays["boundaries"].astype(int);q=q_raw.astype(int)
        if b[0]!=0 or b[-1]!=n-1 or np.any(np.diff(b)<=0):raise ValueError("Boundaries must include start and final observation")
        if not len(q) or q[0]!=0 or q[-1]>=n-1 or np.any(np.diff(q)<=0):raise ValueError("Queries must be ordered nonterminal observation indices")
        observed=arrays.get("observation_indices")
        if observed is None:
            observed=np.arange(n,dtype=np.int64)
        if (observed.ndim!=1 or observed.dtype.kind not in "iu" or not len(observed)
                or observed[0]!=0 or observed[-1]>=n or np.any(observed[1:]<=observed[:-1])):
            raise ValueError("observation_indices must be strictly increasing integer control-row indices starting at zero")
        self.observation_indices=observed.astype(np.int64,copy=False)
        self.arrays=arrays;self.times=t;self.boundaries=b;self.queries=q
        self.tensors={k:torch.as_tensor(arrays[k],device=device,dtype=torch.float32) for k in ("visual","proprio","commands","language")}

    def observed_between(self,last,index):
        """Visible control-row indices in the interval (last, index]."""
        left,right=np.searchsorted(self.observation_indices,[last,index],side="right")
        return self.observation_indices[left:right]

    def latest_observation_index(self,query):
        """Last available visual observation at this control-row query."""
        if query<0 or query>=len(self.times):
            raise ValueError("Query must be a control-row index in the episode")
        return int(self.observation_indices[np.searchsorted(self.observation_indices,query,side="right")-1])

    def observation_history(self,index,count=4,*,pad=True):
        """Return up to count available frames; native XR-1 left-pads at reset."""
        if count<1 or index<0 or index>=len(self.times):
            raise ValueError("Expected a positive frame count and a control-row index in the episode")
        end=np.searchsorted(self.observation_indices,index,side="right")
        history=self.observation_indices[max(0,end-count):end]
        if pad and len(history)<count:
            return np.pad(history,(count-len(history),0),mode="edge")
        return history

    def endpoint(self,time):
        i=int(np.searchsorted(self.times,time,side="left"))
        j=int(np.searchsorted(self.boundaries,i,side="right"))
        if j==len(self.boundaries):return None
        endpoint=int(self.boundaries[j])
        if endpoint==len(self.times)-1 and self.meta.get("truncated",False):return None
        return endpoint
    def command_history(self,index):
        return [(float(self.times[j]),float(self.times[j+1]),self.tensors["commands"][j])
                for j in range(max(0,int(np.searchsorted(self.times,self.times[index]-.5))-1),index)]
    def native_batch(self,index):
        # Native processor outputs are external assets, never part of the code archive.
        pattern=self.meta.get("native_batch_pattern")
        if pattern is None:raise ValueError("Configure native_batch_pattern or supply a batch provider")
        batch=torch.load(self.root/pattern.format(index=index),map_location=self.tensors["visual"].device,weights_only=True)
        if "native_input_recipe" in self.meta and batch.get("native_input_recipe")!=self.meta["native_input_recipe"]:
            raise ValueError("Native batch preprocessing recipe differs from the trajectory manifest")
        return batch

def split_trajectories(entries,seed=42,train_fraction=.7):
    """Split the demonstration pool by task, preserving existing held-out rows."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must lie strictly between 0 and 1")
    rng=np.random.default_rng(seed)
    out=[dict(entry) for entry in entries]
    by={}
    for entry in out:
        if entry.get("split") not in ("test","dev"):
            by.setdefault(entry["task"],[]).append(entry)
    for task in sorted(by):
        items=sorted(by[task],key=lambda x:x["id"])
        eligible=[row for row in items if row.get("split")!="val"]
        ntrain=min(int(len(items)*train_fraction),len(eligible))
        for rank,index in enumerate(rng.permutation(len(eligible))):
            eligible[index]["split"]="train" if rank<ntrain else "val"
    return out

def simulation_splits(entries):
    """Preserve complete explicit assignments, or split an unassigned pool 70/30."""
    entries=[dict(e) for e in entries]
    if any(e.get('split') not in (None,'train','val','dev','test') for e in entries):
        raise ValueError('Unknown split; refusing to reassign a possibly held-out trajectory')
    pool=[e for e in entries if e.get('split') not in ('dev','test')]
    if any(str(e.get('group','')).lower()=='open' for e in pool):
        raise ValueError('RoboDojo Open may not enter training or validation')
    assigned=[e.get('split') in ('train','val') for e in pool]
    if any(assigned) and not all(assigned):
        raise ValueError('Partially assigned train/val pool; provide a complete split or leave it unassigned')
    if not all(assigned):
        entries=split_trajectories(entries,seed=42,train_fraction=.7)
    by={}
    for e in entries:
        if e.get('split') in ('train','val'):
            by.setdefault(e['task'],set()).add(e['split'])
    if not by or any(parts!={'train','val'} for parts in by.values()):
        raise ValueError('Every training task needs at least one complete train and validation trajectory')
    return entries


def training_statistics(entries,root):
    def update(acc,values):
        x=np.asarray(values,dtype=np.float64)
        if not len(x):return acc
        if not np.isfinite(x).all():raise ValueError('Non-finite training statistics input')
        count,mean,m2=acc;batch=len(x);batch_mean=x.mean(0);batch_m2=((x-batch_mean)**2).sum(0)
        if count==0:return batch,batch_mean,batch_m2
        delta=batch_mean-mean;total=count+batch
        return total,mean+delta*(batch/total),m2+batch_m2+delta**2*(count*batch/total)
    states=(0,None,None);effects=(0,None,None)
    for e in entries:
        if e["split"]!="train":continue
        with np.load(Path(root)/e["features"],allow_pickle=False) as z:
            states=update(states,z["proprio"])
            b=z["boundaries"].astype(int)
            if e.get("truncated",False):b=b[:-1]
            visual=z["visual"]
            if len(b)>1:effects=update(effects,visual[b[1:]]-visual[b[:-1]])
    if not states[0]:raise ValueError("No training trajectories")
    # With no observed endpoints the effect objective is unused.
    effect_scale=np.maximum(np.sqrt(effects[2]/effects[0]),1e-3) if effects[0] else np.ones(visual.shape[-1])
    return dict(proprio_mean=states[1].tolist(),proprio_std=np.maximum(np.sqrt(states[2]/states[0]),1e-6).tolist(),effect_scale=effect_scale.tolist())
