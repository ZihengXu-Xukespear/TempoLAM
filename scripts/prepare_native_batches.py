"""Export native processor outputs using referenced three-camera demonstrations."""
import argparse,json,os,re
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from tempolam.data import load_manifest,Episode
from tempolam.native_inputs import native_messages,native_input_recipe
from tempolam.pipeline import camera_paths


def history_rows(episode, index, legacy_stride):
    if "observation_indices" in episode.arrays:
        return episode.observation_history(index,4)
    if legacy_stride is None:
        raise ValueError("Legacy episodes without observation_indices require --history-stride")
    return [max(0,int(index)-k*legacy_stride) for k in (3,2,1,0)]


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")

def action_targets(commands,index,horizon,mask):
    """Copy normalized continuous controls and mask the incomplete final chunk."""
    mask=mask[:,:horizon]
    if mask.shape!=(1,horizon,commands.shape[-1]):
        raise ValueError("Native action mask must cover the requested horizon and command dimensions")
    actions=torch.zeros_like(mask,dtype=torch.float32)
    valid=torch.zeros_like(mask,dtype=torch.bool)
    count=min(horizon,len(commands)-1-index)
    actions[0,:count]=commands[index:index+count]
    valid[0,:count]=mask[0,:count].bool()
    return mask,actions,valid

def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",required=True);p.add_argument("--data-root",required=True);p.add_argument("--processor",required=True);p.add_argument("--robot-type",required=True)
    p.add_argument("--output",required=True);p.add_argument("--output-manifest",required=True);p.add_argument("--horizon",type=int,required=True)
    p.add_argument("--history-stride",type=int,help="Dense-row stride for legacy episodes without observation_indices; explicit observation clocks already select the frames")
    a=p.parse_args()
    if a.horizon<1 or (a.history_stride is not None and a.history_stride<1):p.error("horizon and history stride must be positive")
    target=Path(a.output_manifest)
    if target.exists():raise FileExistsError(f"Use a new output manifest; preserving {target}")
    from transformers import AutoProcessor
    processor=AutoProcessor.from_pretrained(a.processor,trust_remote_code=True,use_fast=False)
    root=Path(a.data_root);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    entries=load_manifest(a.manifest)
    for e in entries:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+",e["id"]) or e["id"] in (".",".."):raise ValueError("Use a simple unique trajectory ID")
        ep=Episode(e,root);cameras=camera_paths(e,e.get('camera_root',root))
        recipe=native_input_recipe(a.robot_type,cameras,"observation_indices" in ep.arrays,a.history_stride)
        for index in ep.queries:
            indices=history_rows(ep,int(index),a.history_stride)
            videos={key:[read_rgb(root/paths[j]) for j in indices] for key,paths in cameras.items()}
            messages=native_messages(videos,e["instruction"],a.robot_type)
            data=dict(processor.apply_chat_template(messages,tokenize=True,return_dict=True,return_tensors="pt",do_resize=False,state=ep.arrays["proprio"][indices][None],robot_type=a.robot_type))
            state=data.pop("state")
            mask,actions,valid=action_targets(ep.tensors["commands"],int(index),a.horizon,data.pop("action_mask"))
            dest=out/e["id"];dest.mkdir(parents=True,exist_ok=True)
            with (dest/f"{int(index)}.pt").open("xb") as stream:
                torch.save(dict(vlm_inputs=data,state=state,action_mask=mask,action=actions,loss_mask=valid,
                                native_input_recipe=recipe),stream)
        e["native_batch_pattern"]=Path(os.path.relpath(out/e["id"]/"{index}.pt",root)).as_posix()
        e["native_input_recipe"]=recipe
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("x") as stream:
        json.dump(entries,stream,indent=2)
    print(str(target))
if __name__=="__main__":main()
