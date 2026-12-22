import argparse,json
from pathlib import Path
import numpy as np
import torch
from tempolam.models import TempoLAMCore,ModelConfig
from tempolam.baselines import PoolingECE,GRUECE
from tempolam.data import load_manifest,Episode

def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",required=True);p.add_argument("--manifest",required=True);p.add_argument("--data-root",required=True);p.add_argument("--entries",required=True,help="Independent diagnostic entry indices, trajectory ID and evaluation labels")
    p.add_argument("--output",required=True);p.add_argument("--device",default="cuda");p.add_argument("--encoder",choices=["ece","pool","gru"],default="ece")
    a=p.parse_args();ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
    core={"ece":TempoLAMCore,"pool":PoolingECE,"gru":GRUECE}[a.encoder](ModelConfig(**ck["config"])).to(a.device).eval();core.load_state_dict(ck["core"])
    entries=json.loads(Path(a.entries).read_text());lookup={e["id"]:e for e in load_manifest(a.manifest)};by={}
    for row in entries:by.setdefault(row["trajectory"],[]).append(row)
    embeddings=[];dinos=[];metadata=[];stats=ck["statistics"]
    with torch.no_grad():
        for trajectory,events in by.items():
            ep=Episode(lookup[trajectory],a.data_root,a.device);last=-1
            ref=ep.tensors["visual"];mean=ref.new_tensor(stats["proprio_mean"]);std=ref.new_tensor(stats["proprio_std"])
            memory=ref.new_empty(1,0,128)
            for event in sorted(events,key=lambda x:x["index"]):
                index=event["index"]
                if type(index) is not int or index<=last or index>=len(ep.times):
                    raise ValueError(f"Expected a distinct integer entry index in range: {trajectory}/{index}")
                # Independent annotations define entries even if two query
                # times see the same image. Commit one code per annotation.
                history=ep.observation_history(index,count=core.config.history,pad=False)
                states=core.encode_states(ref[history],(ep.tensors["proprio"][history]-mean)/std)
                context=core.encode_context(states[None],memory,ep.tensors["language"][None])
                code=core.encode_code(context[0,-1])
                embeddings.append(code.cpu().numpy());dinos.append(ref[history].mean(0).cpu().numpy());metadata.append(event)
                memory=torch.cat((memory,code.view(1,1,-1)),dim=1)[:,-core.config.memory:]
                last=index
    np.savez_compressed(a.output,**{a.encoder:np.stack(embeddings),"dino":np.stack(dinos)})
    Path(str(a.output)+".metadata.json").write_text(json.dumps(metadata,indent=2))
if __name__=="__main__":main()
