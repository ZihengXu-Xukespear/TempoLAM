import argparse,json,random
import numpy as np
import torch
from tempolam.models import ModelConfig,TempoLAMCore
from tempolam.baselines import PoolingECE,GRUECE
from tempolam.data import load_manifest,load_symbol
from tempolam.xr1 import load_native
from tempolam.training import Trainer,LEGACY_EARLY_STOPPING

def main():
    p=argparse.ArgumentParser(description="Joint causal TempoLAM training")
    p.add_argument("--config",required=True);p.add_argument("--manifest",required=True);p.add_argument("--data-root",required=True)
    p.add_argument("--statistics",required=True);p.add_argument("--xr1-checkpoint",required=True);p.add_argument("--output",required=True)
    p.add_argument("--epochs",type=int,help="Epoch budget (config epochs, otherwise 10)");p.add_argument("--max-updates",type=int,help="Optional maximum optimizer-update budget");p.add_argument("--resume");p.add_argument("--device",default="cuda")
    p.add_argument("--legacy-early-stopping",action="store_true",help="Use the earlier release's patience=3 protocol, including for resuming its checkpoints")
    p.add_argument("--native-factory");p.add_argument("--native-loader",help="module:function(checkpoint, device, finetune) -> XR1Bridge");p.add_argument("--batch-provider");p.add_argument("--encoder",choices=["ece","pool","gru"],default="ece")
    a=p.parse_args();c=json.load(open(a.config));seed=c.get("seed",42)
    epochs=a.epochs if a.epochs is not None else c.get("epochs",10)
    if not isinstance(epochs,int) or isinstance(epochs,bool) or epochs<1:p.error("epochs must be positive")
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if a.encoder!="ece" and c.get("variant","full")!="full":p.error("Matched encoder comparisons use full variant")
    cls={"ece":TempoLAMCore,"pool":PoolingECE,"gru":GRUECE}[a.encoder]
    core=cls(ModelConfig(**c.get("model",{})),c.get("variant","full")).to(a.device)
    loader=a.native_loader or c.get("native_loader")
    if loader and a.native_factory:p.error("Choose native-loader or native-factory")
    bridge=(load_symbol(loader)(a.xr1_checkpoint,a.device,c.get("finetune_backbone",False),**c.get("native_loader_kwargs",{})) if loader else
            load_native(a.xr1_checkpoint,a.device,load_symbol(a.native_factory) if a.native_factory else None,c.get("finetune_backbone",False)))
    t=Trainer(core,bridge,load_manifest(a.manifest),a.data_root,json.load(open(a.statistics)),a.output,seed,
              lr=c.get("learning_rate",2e-5),window=c.get("unroll",16),effective_batch=c.get("effective_batch",64),
              threshold=c.get("boundary_threshold",.5),batch_provider=load_symbol(a.batch_provider or c.get("batch_provider")) if (a.batch_provider or c.get("batch_provider")) else None,
              early_stopping=LEGACY_EARLY_STOPPING if a.legacy_early_stopping else c.get("early_stopping"))
    if a.resume:t.resume(a.resume)
    t.fit(epochs,a.max_updates)
if __name__=="__main__":main()
