import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from tempolam.data import load_symbol

def main():
    p=argparse.ArgumentParser(description="Measure a complete preprocessing + policy callable; no fabricated inputs/results")
    p.add_argument("--factory",required=True,help="module:function(config) -> zero-argument callable including preprocessing, observe and act")
    p.add_argument("--config",required=True);p.add_argument("--output",required=True);p.add_argument("--warmup",type=int,default=10);p.add_argument("--calls",type=int,default=100)
    a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError("GPU timing requires a CUDA device")
    if a.calls<2 or a.warmup<0:raise ValueError("Invalid measurement counts")
    cfg=json.loads(Path(a.config).read_text());call=load_symbol(a.factory)(cfg)
    prepare=getattr(call,"prepare",None)
    for _ in range(a.warmup):
        if prepare:prepare()
        call()
    device=torch.device(cfg.get("device","cuda"))
    lat=[];peak_reserved=0
    for _ in range(a.calls):
        if prepare:prepare()
        torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
        t=time.perf_counter();call();torch.cuda.synchronize(device)
        lat.append((time.perf_counter()-t)*1000)
        peak_reserved=max(peak_reserved,torch.cuda.max_memory_reserved(device))
    result=dict(calls=a.calls,warmup=a.warmup,horizon=cfg["horizon"],batch_size=1,input_preprocessing_included=True,
                p50_ms=float(np.percentile(lat,50)),p95_ms=float(np.percentile(lat,95)),peak_reserved_gib=peak_reserved/2**30,
                latency_ms=lat,gpu=torch.cuda.get_device_name(device))
    Path(a.output).write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
