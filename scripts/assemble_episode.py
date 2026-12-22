"""Join explicit native-interface telemetry, frozen features and instruction embedding."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from tempolam.preprocessing import normalize_commands,pooled_instruction
from tempolam.data import Episode

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--visual",required=True,help="NPZ from extract_features.py")
    p.add_argument("--telemetry",required=True,help="NPZ with timestamps, proprio, raw_commands [N,60] in native coordinate order, and query_indices")
    p.add_argument("--instruction",required=True)
    p.add_argument("--xr1-checkpoint",required=True)
    p.add_argument("--robot-type",required=True)
    p.add_argument("--language",help="Optional precomputed contextual instruction vector NPY [2560]")
    p.add_argument("--observation-stride",type=int,default=1,
                   help="Keep every Nth control row as a policy observation, preserving every executed command")
    p.add_argument("--device",default="cuda");p.add_argument("--output",required=True)
    a=p.parse_args()
    if a.observation_stride<1:p.error("observation stride must be positive")
    from transformers import AutoProcessor
    processor=AutoProcessor.from_pretrained(a.xr1_checkpoint,trust_remote_code=True,use_fast=False)
    with np.load(a.visual,allow_pickle=False) as f:
        arrays={k:f[k] for k in ("visual","boundaries")}
    with np.load(a.telemetry,allow_pickle=False) as f:
        arrays.update({k:f[k] for k in ("timestamps","proprio","query_indices")})
        arrays["commands"]=normalize_commands(f["raw_commands"],processor.action_config[a.robot_type])
    if a.language:
        arrays["language"]=np.load(a.language,allow_pickle=False)
    else:
        from tempolam.xr1 import load_native
        bridge=load_native(a.xr1_checkpoint,a.device)
        arrays["language"]=pooled_instruction(bridge.model,processor.tokenizer,a.instruction,a.device)[0].float().cpu().numpy()
    n=len(arrays["timestamps"])
    arrays["observation_indices"]=np.arange(0,n,a.observation_stride,dtype=np.int64)
    for name,shape in {"visual":(n,1536),"proprio":(n,60),"commands":(n,60),"language":(2560,)}.items():
        if arrays[name].shape!=shape or not np.isfinite(arrays[name]).all():raise ValueError("Invalid shape/value for "+name)
    target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=target.parent,suffix=".npz",delete=False) as temp:
        pending=Path(temp.name)
    try:
        np.savez_compressed(pending,**arrays)
        Episode({"features":pending.name},target.parent)
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    print(str(target))
if __name__=="__main__":main()
