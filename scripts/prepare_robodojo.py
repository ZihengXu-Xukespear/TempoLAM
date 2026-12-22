"""Export XPolicyLab RoboDojo XR-1 JSON trajectories to TempoLAM arrays/caches."""
import argparse,json,math,re
from pathlib import Path
import numpy as np
import torch
from tempolam.robodojo import NativeTrajectoryReader
from tempolam.data import training_statistics

def read_manifest(path):
    rows=json.loads(Path(path).read_text())
    if not isinstance(rows,list) or not rows:raise ValueError("manifest must be a non-empty JSON list")
    ids=[x.get("id") for x in rows]
    if any(not x or not re.fullmatch(r"[A-Za-z0-9_.-]+",x) or x in (".","..") for x in ids) or len(set(ids))!=len(ids):raise ValueError("IDs must be unique simple filenames")
    return rows

def resolve_manifest_paths(rows,manifest_path):
    """Resolve external source paths against the manifest location, never CWD."""
    base=Path(manifest_path).resolve().parent
    path_keys=("trajectory_json","visual_features_npz","language_npy")
    for row in rows:
        for key in path_keys:
            value=Path(row[key])
            row[key]=str((base/value).resolve() if not value.is_absolute() else value.resolve())
        row["camera_frames"]={
            camera:[str((base/Path(value)).resolve() if not Path(value).is_absolute() else Path(value).resolve()) for value in paths]
            for camera,paths in row["camera_frames"].items()
        }
    return rows

class FrameSequence:
    def __init__(self,paths):self.paths=paths
    def __len__(self):return len(self.paths)
    def __getitem__(self,index):
        from PIL import Image
        with Image.open(self.paths[index]) as image:return image.convert("RGB")

def export_entry(reader,row,root,query_stride,control_hz,device):
    for key in ("task","split","trajectory_json","instruction","image_keys","camera_frames","visual_features_npz","language_npy"):
        if key not in row:raise ValueError(f"manifest row misses {key}")
    if row["split"] not in ("train","val","test","dev"):raise ValueError("invalid split")
    if str(row.get("group","")).lower()=="open" and row["split"] in ("train","val"):
        raise ValueError("RoboDojo Open trajectories must be assigned to evaluation")
    if len(row["image_keys"])!=3 or len(set(row["image_keys"]))!=3:raise ValueError("image_keys must be three distinct camera names")
    if not math.isclose(control_hz,25.,abs_tol=1e-8):raise ValueError("official RoboDojo XR-1 data uses 25 Hz")
    if query_stride<1:raise ValueError("query_stride must be positive")
    if query_stride>reader.horizon:raise ValueError(f"query_stride ({query_stride}) must not exceed action horizon ({reader.horizon})")
    traj=json.loads(Path(row["trajectory_json"]).read_text());n=int(traj["num_frames"])
    ts=np.asarray(row.get("timestamps",np.arange(n,dtype=np.float64)/control_hz),np.float64)
    if ts.shape!=(n,) or not np.isfinite(ts).all():
        raise ValueError("Expected finite timestamps [N]")
    if not np.allclose(np.diff(ts),1/control_hz,rtol=0.,atol=1e-5):
        raise ValueError("One-command-per-frame RoboDojo export requires a regular 25 Hz grid; "
                         "irregular or dropped observations require an independently recorded command timeline")
    with np.load(row["visual_features_npz"],allow_pickle=False) as f:
        visual=np.asarray(f["visual"],np.float32);bounds=np.asarray(f["boundaries"],np.int64)
    language=np.asarray(np.load(row["language_npy"],allow_pickle=False),np.float32).reshape(-1)
    if visual.shape!=(n,1536) or not np.isfinite(visual).all():raise ValueError(f"visual cache must be finite [{n},1536]")
    if language.shape!=(2560,) or not np.isfinite(language).all():raise ValueError("native contextual language vector must be finite [2560]")
    if len(bounds)<2 or bounds[0]!=0 or bounds[-1]!=n-1 or np.any(np.diff(bounds)<=0):raise ValueError("UVD boundaries must strictly cover 0..N-1")
    queries=np.arange(0,n-1,query_stride,dtype=np.int64)
    if not len(queries):raise ValueError("trajectory contains no executable queries")
    camera_paths=row["camera_frames"]
    if any(k not in camera_paths or len(camera_paths[k])!=n for k in row["image_keys"]):raise ValueError("all three camera path lists must align with trajectory frames")
    cameras={key:FrameSequence(camera_paths[key]) for key in row["image_keys"]}
    commands=reader.executed_commands(traj,queries)
    if len(commands)!=n-1:raise ValueError(f"chunk commands cover {len(commands)} of {n-1} transitions")
    u=np.zeros((n,60),np.float32)
    for i,(t0,t1,a) in enumerate(commands):
        if not math.isclose(t0,i/control_hz,abs_tol=1e-7) or not math.isclose(t1,(i+1)/control_hz,abs_tol=1e-7):raise ValueError("command times do not align with 25-Hz samples")
        u[i]=np.asarray(a,np.float32)
    feature_rel=Path("features")/(row["id"]+".npz");batch_rel=Path("native_batches")/row["id"]
    feature_path=root/feature_rel;batch_dir=root/batch_rel
    feature_path.parent.mkdir(parents=True,exist_ok=True);batch_dir.mkdir(parents=True,exist_ok=True)
    if feature_path.exists():raise FileExistsError(feature_path)
    for ix in queries:
        dest=batch_dir/f"{int(ix)}.pt"
        if dest.exists():raise FileExistsError(dest)
        payload=reader.batch(traj,int(ix),row["instruction"],row["image_keys"],cameras,device=device)
        torch.save(payload,dest)
    proprio=np.stack([reader._state(traj,i)[0] for i in range(n)]).astype(np.float32)
    np.savez_compressed(feature_path,timestamps=ts,visual=visual,proprio=proprio,commands=u,language=language,boundaries=bounds,query_indices=queries)
    return {"id":row["id"],"task":row["task"],"split":row["split"],"features":feature_rel.as_posix(),"native_batch_pattern":(batch_rel/"{index}.pt").as_posix(),"truncated":bool(row.get("truncated",False))}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",required=True,help="External trajectory list; schema documented in docs/robodojo.md")
    p.add_argument("--checkpoint",required=True,help="Official XR-1 model directory containing config.py")
    p.add_argument("--processor",required=True);p.add_argument("--policy-root",required=True,help="XPolicyLab/policy/Xiaomi_Robotics_1")
    p.add_argument("--data-root",required=True);p.add_argument("--output-manifest",required=True)
    p.add_argument("--control-hz",type=float,default=25.);p.add_argument("--query-stride",type=int,default=30);p.add_argument("--device",default="cuda")
    a=p.parse_args();reader=NativeTrajectoryReader(a.checkpoint,a.processor,a.policy_root)
    if reader.horizon!=30:raise ValueError(f"RoboDojo XR-1 requires a 30-step action horizon; checkpoint says {reader.horizon}")
    root=Path(a.data_root).resolve();root.mkdir(parents=True,exist_ok=True)
    manifest_path=Path(a.manifest).resolve()
    rows=resolve_manifest_paths(read_manifest(manifest_path),manifest_path)
    entries=[export_entry(reader,x,root,a.query_stride,a.control_hz,a.device) for x in rows]
    out=Path(a.output_manifest).resolve();out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(out)
    stats_path=root/"statistics.json"
    if stats_path.exists():raise FileExistsError(stats_path)
    stats=training_statistics(entries,root)
    stats_path.write_text(json.dumps(stats,indent=2)+"\n")
    out.write_text(json.dumps(entries,indent=2)+"\n")
    print(json.dumps({"trajectories":len(entries),"train":sum(e["split"]=="train" for e in entries),"val":sum(e["split"]=="val" for e in entries),"manifest":str(out),"data_root":str(root)},indent=2))
if __name__=="__main__":main()
