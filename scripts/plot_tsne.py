import argparse,json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument("--embeddings",required=True,help="NPZ with ece and dino arrays for the same events")
    p.add_argument("--metadata",required=True);p.add_argument("--classes",nargs=8,required=True);p.add_argument("--output",required=True)
    p.add_argument("--paper-cohort",action="store_true",help="Check the 317 TEST events and 197 displayed points from Figure 5")
    a=p.parse_args()
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z=np.load(a.embeddings,allow_pickle=False);meta=json.loads(Path(a.metadata).read_text())
    if len(meta)<=30:raise ValueError("Perplexity 30 requires more than 30 events")
    if len(set(a.classes))!=8:raise ValueError("Eight distinct display classes required")
    labels_by_row=[m.get("event_class",m["semantic"]) for m in meta]
    if a.paper_cohort and (len(meta)!=317 or sum(v in a.classes for v in labels_by_row)!=197):
        raise ValueError("Figure 5 requires 317 input events and 197 displayed events")
    colors=plt.get_cmap("tab10");fig,axes=plt.subplots(1,2,figsize=(6,2.4));coords={}
    for ax,name in zip(axes,["ece","dino"]):
        if len(z[name])!=len(meta):raise ValueError("Metadata/embedding mismatch")
        coords[name]=TSNE(n_components=2,metric="cosine",perplexity=30,random_state=42,max_iter=1000,init="random").fit_transform(z[name])
        for k,label in enumerate(a.classes):
            ix=np.array([v==label for v in labels_by_row]);v=coords[name][ix]
            ax.scatter(v[:,0],v[:,1],s=6,color=colors(k),alpha=.8,label=label)
        ax.set_title("ECE" if name=="ece" else "DINOv2");ax.set_xlabel("t-SNE 1")
    axes[0].set_ylabel("t-SNE 2")
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc="lower center",ncol=4,fontsize=6)
    fig.tight_layout(rect=(0,.15,1,1));fig.savefig(a.output,bbox_inches="tight");np.savez(str(a.output)+".coordinates.npz",**coords)
if __name__=="__main__":main()
