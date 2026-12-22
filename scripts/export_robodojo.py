"""Export official RoboDojo simulation HDF5 demonstrations to a training-source manifest."""
import argparse
import json
from pathlib import Path

from tempolam.robodojo_data import export_dataset, external_output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, required=True, help="Downloaded data/RoboDojo directory")
    p.add_argument("--output-root", type=Path, required=True, help="New directory for frames and manifest.json")
    p.add_argument("--xpolicylab-root", type=Path, required=True, help="Pinned XPolicyLab checkout")
    p.add_argument("--tasks", nargs="+", help="Explicit subset of official task directory names")
    p.add_argument("--episodes-per-task", type=int, default=100)
    a = p.parse_args()
    external_output(a.output_root, Path(__file__).resolve().parents[1])
    rows = export_dataset(a.source_root, a.output_root, a.xpolicylab_root, a.tasks, a.episodes_per_task)
    print(json.dumps(dict(manifest=str(a.output_root.resolve() / "manifest.json"),
                          selection=rows[0]["selection"], episodes=len(rows),
                          train=sum(r["split"] == "train" for r in rows),
                          val=sum(r["split"] == "val" for r in rows)), indent=2))


if __name__ == "__main__":
    main()
