"""Plan or fetch the 28-task RoboDojo simulation training collection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from tempolam.robodojo_data import DATASET, REVISION, external_output, selection, source_name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", help="Explicit subset of official task directory names")
    p.add_argument("--episodes-per-task", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--execute", action="store_true", help="Download files; default prints an offline plan")
    a = p.parse_args()
    a.output_root = external_output(a.output_root, Path(__file__).resolve().parents[1])
    names, scope = selection(a.tasks, a.episodes_per_task)
    if a.workers < 1:
        p.error("--workers must be positive")
    files = [f"data/RoboDojo/{source_name(task, i)}" for task in names
             for i in range(a.episodes_per_task)]
    summary = dict(repo=DATASET, revision=REVISION, selection=scope, tasks=names,
                   episodes_per_task=a.episodes_per_task, files=len(files),
                   source_root=str(a.output_root.resolve() / "data" / "RoboDojo"))
    if a.execute:
        from huggingface_hub import hf_hub_download

        def fetch(name):
            return hf_hub_download(DATASET, name, repo_type="dataset", revision=REVISION,
                                   local_dir=a.output_root)

        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            local = [Path(path) for path in pool.map(fetch, files)]
        summary["bytes_on_disk"] = sum(path.stat().st_size for path in local)
        summary["completed_utc"] = datetime.now(timezone.utc).isoformat()
        fingerprint = hashlib.sha256("\n".join(files).encode()).hexdigest()[:16]
        dest = a.output_root / f"robodojo-download-{fingerprint}.json"
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=a.output_root,
                                         suffix=".tmp", delete=False) as stream:
            json.dump(dict(status="downloaded", **summary), stream, indent=2)
            stream.write("\n")
        os.replace(stream.name, dest)
        summary["receipt"] = str(dest)
    print(json.dumps(dict(status="downloaded" if a.execute else "plan", **summary), indent=2))


if __name__ == "__main__":
    main()
