import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from tempolam.preprocessing import DINOFeatures,discover_boundaries

def main():
    p=argparse.ArgumentParser();p.add_argument("--frames",required=True,help="JSON list of primary-view RGB paths in timestamp order")
    p.add_argument("--dinov2-source",required=True);p.add_argument("--dinov2-weights",required=True);p.add_argument("--uvd-config",required=True)
    p.add_argument("--output",required=True);p.add_argument("--device",default="cuda");p.add_argument("--batch-size",type=int,default=16)
    a=p.parse_args();paths=json.loads(Path(a.frames).read_text());model=DINOFeatures(a.dinov2_source,a.dinov2_weights,a.device)
    chunks=[]
    for j in range(0,len(paths),a.batch_size):
        images=[Image.open(x).convert("RGB") for x in paths[j:j+a.batch_size]]
        chunks.append(model(images).cpu().numpy())
        for im in images:im.close()
    features=np.concatenate(chunks);cfg=json.loads(Path(a.uvd_config).read_text())
    boundaries=discover_boundaries(features,**cfg)
    np.savez_compressed(a.output,visual=features,boundaries=boundaries)
if __name__=="__main__":main()
