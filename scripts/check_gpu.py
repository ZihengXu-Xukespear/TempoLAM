"""Run a seeded CUDA forward/backward witness on TempoLAMCore."""
import argparse,json,random
import numpy as np
import torch
from tempolam.models import ModelConfig,TempoLAMCore

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=42);p.add_argument('--output');a=p.parse_args()
 if not torch.cuda.is_available():raise SystemExit('CUDA is required; check the cu128 environment and NVIDIA driver')
 torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed);np.random.seed(a.seed);random.seed(a.seed)
 device=torch.device('cuda:0');cfg=ModelConfig()
 model=TempoLAMCore(cfg).to(device).train()
 visual=torch.randn(2,cfg.visual_dim,device=device);proprio=torch.randn(2,cfg.proprio_dim,device=device);states=model.encode_states(visual,proprio)
 context=model.encode_context(states[:,None,:].expand(-1,3,-1),torch.randn(2,2,128,device=device),torch.randn(2,cfg.language_dim,device=device))
 code=model.encode_code(context[:,-1]);r=model.atm_mapper(torch.randn(2,512+2*cfg.action_dim,device=device));loss=code.square().mean()+r.square().mean()+model.event_residual(code).square().mean()+model.tempo_residual(r).square().mean();loss.backward()
 grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
 if not grads or not all(torch.isfinite(g).all().item() for g in grads) or not any(torch.count_nonzero(g).item() for g in grads):raise SystemExit('CUDA backward produced missing or non-finite gradients')
 result={'seed':a.seed,'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name(device),'capability':list(torch.cuda.get_device_capability(device)),'loss':float(loss.detach().cpu()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'finite_gradients':True}
 text=json.dumps(result,indent=2);print(text)
 if a.output:open(a.output,'w',encoding='utf-8').write(text+'\n')
if __name__=='__main__':main()
