import argparse,json
from pathlib import Path
import numpy as np
import torch
from tempolam.models import TempoLAMCore,ModelConfig
from tempolam.runtime import RuntimeState,observe,step
from tempolam.data import load_manifest,Episode

def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",required=True);p.add_argument("--manifest",required=True);p.add_argument("--data-root",required=True);p.add_argument("--output",required=True);p.add_argument("--device",default="cuda")
    a=p.parse_args();ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
    from tempolam.baselines import PoolingECE,GRUECE
    cls={"TempoLAMCore":TempoLAMCore,"PoolingECE":PoolingECE,"GRUECE":GRUECE}[ck.get("encoder","TempoLAMCore")]
    core=cls(ModelConfig(**ck["config"]),ck["variant"]).to(a.device).eval();core.load_state_dict(ck["core"])
    if core.variant not in ["full","ece_only"]:raise ValueError("This variant has no boundary head")
    stats=ck["statistics"];probs=[];labels=[]
    with torch.no_grad():
        for e in load_manifest(a.manifest):
            if e["split"]!="val":continue
            ep=Episode(e,a.data_root,a.device);ref=ep.tensors["visual"];mean=ref.new_tensor(stats["proprio_mean"]);std=ref.new_tensor(stats["proprio_std"])
            st=RuntimeState();last=-1;endpoint=None
            for index in ep.queries:
                for j in ep.observed_between(last,index):
                    observe(core,st,ref[j],(ep.tensors["proprio"][j]-mean)/std,float(ep.times[j]))
                obs=ep.latest_observation_index(index)
                target=bool(endpoint is not None and index>=endpoint)
                out,st=step(core,st,ref[obs],(ep.tensors["proprio"][obs]-mean)/std,ep.tensors["language"],float(ep.times[obs]),ep.command_history(obs),
                            force_entry=target,decision_time=ep.times[index])
                if endpoint is not None:probs.append(float(out["q"]));labels.append(target)
                if out["entry"]:endpoint=ep.endpoint(ep.times[index])
                last=int(index)
    if not labels or not any(labels):raise ValueError("Validation requires observed positive boundaries")
    y=np.array(labels);p=np.array(probs);candidates=np.linspace(.05,.95,91);scores=[]
    for t in candidates:
        pred=p>t;tp=np.sum(pred&y);fp=np.sum(pred&~y);fn=np.sum(~pred&y);scores.append(2*tp/max(1,2*tp+fp+fn))
    i=int(np.argmax(scores));ck["threshold"]=float(candidates[i]);torch.save(ck,a.output)
    Path(str(a.output)+".calibration.json").write_text(json.dumps(dict(split="val",threshold=ck["threshold"],f1=float(scores[i]),queries=len(y)),indent=2))
if __name__=="__main__":main()
