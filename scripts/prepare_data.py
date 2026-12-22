import argparse,json
from tempolam.data import load_manifest,simulation_splits,training_statistics

def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",required=True);p.add_argument("--data-root",required=True);p.add_argument("--output",required=True)
    p.add_argument("--benchmark",choices=["robocasa","robodojo"],default="robocasa",
                   help="Simulation uses per-task 70/30; complete existing assignments are preserved.")
    a=p.parse_args()
    trajectories=load_manifest(a.manifest, allow_unassigned=True)
    if a.benchmark=="robodojo":
        for row in trajectories:
            if str(row.get("group","")).lower()=="open" and row.get("split") not in ("dev","test"):
                p.error("RoboDojo Open trajectories must be supplied in a held-out split")
    entries=simulation_splits(trajectories)
    from pathlib import Path
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    (out/"manifest.json").write_text(json.dumps(entries,indent=2))
    (out/"statistics.json").write_text(json.dumps(training_statistics(entries,a.data_root),indent=2))
if __name__=="__main__":main()
