"""Download pinned official RoboCasa365 pretrain_human300 archives to external storage."""
import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import urllib.request


REV = "7bfc60c9d26c02506d4265cbe0e86b35e6e25d42"
BASE = f"https://raw.githubusercontent.com/robocasa/robocasa/{REV}/robocasa/"
METADATA = {
    "utils/dataset_registry.py": "23e8e31bb56bae80de86c34eafadfe32dd1e1eba6608376152ba9fdda5532a4b",
    "models/assets/box_links/box_links_ds.json": "f6544237349efdf2961657200e817f68c3d34139350c90559611ddd926451c8f",
}


def read_metadata(relative, source):
    if source is None:
        with urllib.request.urlopen(BASE + relative, timeout=45) as response:
            data = response.read()
    else:
        data = (source / "robocasa" / relative).read_bytes()
    if hashlib.sha256(data).hexdigest() != METADATA[relative]:
        raise ValueError(f"Unexpected official metadata contents: {relative}")
    return data


def plan(metadata, selected):
    registry = ast.parse(metadata["utils/dataset_registry.py"])
    node = next(n for n in registry.body if isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "PRETRAINING_TASKS")
    roster = ast.literal_eval(next(k.value for k in node.value.keywords if k.arg == "pretrain300"))
    links = json.loads(metadata["models/assets/box_links/box_links_ds.json"])
    tasks = set(roster) if not selected else set(selected)
    if len(roster) != 300 or len(set(roster)) != 300 or not tasks <= set(roster):
        raise ValueError("Requested tasks must occur in the pinned Human300 roster")
    rows = []
    for key, url in links.items():
        parts = PurePosixPath(key).parts
        if (len(parts) != 5 or parts[0] != "pretrain" or parts[1] not in ("atomic", "composite")
                or parts[2] not in tasks or parts[-1] != "lerobot.tar"):
            continue
        if not url.startswith("https://utexas.box.com/s/"):
            raise ValueError("Unexpected official Box link")
        rows.append(dict(task=parts[2], relative="v1.0/" + key[:-4],
                         url=url.replace("/s/", "/shared/static/") + ".tar"))
    if len(rows) != len(tasks) or {r["task"] for r in rows} != tasks:
        raise ValueError("Missing or duplicate official archives")
    return sorted(rows, key=lambda r: r["task"])


def download(row, output):
    target = output / row["relative"]
    receipt = "human300-source.json"
    if target.exists():
        marker = target / receipt
        if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) == dict(row, revision=REV):
            return
        raise FileExistsError(f"Existing dataset has no matching completion receipt: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        tmp = Path(scratch)
        archive = tmp / "download.tar"
        with urllib.request.urlopen(row["url"], timeout=120) as remote, archive.open("xb") as dest:
            shutil.copyfileobj(remote, dest, length=1024 * 1024)
        with tarfile.open(archive, "r:*") as tf:
            for member in tf:
                name = PurePosixPath(member.name)
                if (member.isdir() and name == PurePosixPath(".")):
                    continue
                if (not name.parts or name.parts[0] != "lerobot" or ".." in name.parts
                        or not (member.isdir() or member.isfile()) or "\\" in member.name):
                    raise ValueError(f"Unexpected archive entry: {member.name}")
                tf.extract(member, tmp, filter="data")
        staged = tmp / "lerobot"
        for req in ("meta/info.json", "meta/modality.json", "meta/episodes.jsonl", "meta/tasks.jsonl"):
            if not (staged / req).is_file():
                raise ValueError(f"Downloaded task is missing {req}")
        (staged / receipt).write_text(json.dumps(dict(row, revision=REV)), encoding="utf-8")
        staged.rename(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-root", required=True, type=Path, help="External/server dataset directory")
    p.add_argument("--robocasa-source", type=Path, help="Optional pinned official checkout for offline metadata")
    p.add_argument("--tasks", nargs="+", help="Select tasks from the 300-task pretraining roster")
    p.add_argument("--execute", action="store_true", help="Download and extract; default only prints the plan")
    a = p.parse_args()
    rows = plan({k: read_metadata(k, a.robocasa_source) for k in METADATA}, a.tasks)
    root = a.output_root.resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]):
        p.error("--output-root must be outside the code release")
    for row in rows:
        print(json.dumps(dict(row, dataset=str(root / row["relative"])), ensure_ascii=False), flush=True)
        if a.execute:
            download(row, root)


if __name__ == "__main__":
    main()
