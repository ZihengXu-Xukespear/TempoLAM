"""Export official RoboCasa365 task archives to the simulation training pipeline."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from tempolam.robocasa_data import export_episode, json_lines, selected_episodes


REV = "7bfc60c9d26c02506d4265cbe0e86b35e6e25d42"


def source_stamp(path):
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


@contextlib.contextmanager
def inputs(args, output):
    if args.collection_root:
        if args.task or args.episode:
            raise ValueError("--task and --episode apply to single-task export")
        receipts = sorted(args.collection_root.resolve().glob("v1.0/pretrain/*/*/*/lerobot/human300-source.json"))
        if not receipts:
            raise ValueError("No completed Human300 downloads found in collection root")
        tasks = []
        for marker in receipts:
            row = json.loads(marker.read_text(encoding="utf-8"))
            if row["revision"] != REV:
                raise ValueError(f"Unrecognized source receipt {marker}")
            tasks.append((row["task"], marker.parent, marker.parent))
        if len({t for t, _, _ in tasks}) != len(tasks):
            raise ValueError("Duplicate task archives")
        if len(tasks) != 300 and not args.allow_partial_collection:
            raise ValueError(f"Full Human300 requires 300 downloaded tasks; found {len(tasks)}. Use --allow-partial-collection for a subset.")
        yield tasks
        return
    if not args.task or not re.fullmatch(r"[A-Za-z0-9_]+", args.task):
        raise ValueError("--task requires the source registry name")
    if args.dataset:
        root = args.dataset.resolve()
        yield [(args.task, root, root)]
        return
    if not args.robocasa_source:
        raise ValueError("--raw-hdf5 requires --robocasa-source for the official converter")
    src = args.robocasa_source.resolve()
    commit = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    if commit != REV:
        raise ValueError(f"Official HDF5 conversion requires RoboCasa commit {REV}")
    raw = args.raw_hdf5.resolve(strict=True)
    # The upstream converter deletes any sibling 'lerobot'. Give it an empty dedicated directory.
    with tempfile.TemporaryDirectory(dir=output, prefix=".hdf5-") as temp:
        alias = Path(temp) / "demo.hdf5"
        try:
            alias.symlink_to(raw)
        except OSError:
            os.link(raw, alias)
        converter = src / "robocasa/scripts/dataset_scripts/convert_hdf5_lerobot.py"
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(src), env.get("PYTHONPATH")]))
        subprocess.run([sys.executable, str(converter), "--raw_dataset_path", str(alias)],
                       check=True, cwd=src, env=env)
        yield [(args.task, alias.parent / "lerobot", raw)]


def export_task(task, root, source, output, args):
    if not re.fullmatch(r"[A-Za-z0-9_]+", task):
        raise ValueError(f"Invalid source task name: {task}")
    meta = root / "meta"
    info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
    if info["codebase_version"] != "v2.1" or info["robot_type"] != "PandaOmron" or info["fps"] != 20:
        raise ValueError("Expected the official 20 Hz PandaOmron LeRobot v2.1 dataset")
    modality = json.loads((meta / "modality.json").read_text(encoding="utf-8"))
    label_rows = json_lines(meta / "tasks.jsonl")
    labels = {r["task_index"]: r["task"] for r in label_rows}
    if len(label_rows) != len(labels):
        raise ValueError("Duplicate language IDs in task table")
    episodes = json_lines(meta / "episodes.jsonl")
    if len(episodes) != info["total_episodes"]:
        raise ValueError("Incomplete episodes.jsonl")
    episodes = selected_episodes(episodes, args.episode, args.subset_seed)
    if args.collection_root and len(episodes) != 100:
        raise ValueError(f"Expected 100 demonstrations for downloaded Human300 task {task}")
    for row in episodes:
        index = int(row["episode_index"])
        final = output / f"{task}-ep{index:06d}"
        selectors = dict(episode_index=index, episode_chunk=index // info["chunks_size"])
        stamps = [source_stamp(source)] if source.is_file() else [
            source_stamp(path) for path in [meta / "info.json", meta / "modality.json", meta / "tasks.jsonl",
            root / info["data_path"].format(**selectors),
            *(root / info["video_path"].format(video_key=v["original_key"], **selectors)
              for k,v in modality["video"].items() if k in ("robot0_agentview_left","robot0_agentview_right","robot0_eye_in_hand"))]]
        identity = dict(schema=1, source=stamps, episode=index, length=int(row["length"]), stride=args.query_stride,
                        subset_seed=args.subset_seed)
        if final.exists():
            saved = json.loads((final / "export.json").read_text(encoding="utf-8"))
            if saved["identity"] != identity or saved["entry"]["artifact_root"] != str(output):
                raise FileExistsError(f"Existing episode has different source, location or query stride: {final}")
            entry = saved["entry"]
            if "cameras" in entry:
                # Upgrade an earlier completed export without decoding its videos again.
                views = entry.pop("cameras")
                sidecar = final / "cameras.json"
                entry["cameras_file"] = sidecar.relative_to(output).as_posix()
                with tempfile.TemporaryDirectory(dir=final) as temp:
                    pending = Path(temp) / "cameras.json"
                    pending.write_text(json.dumps(views, separators=(",", ":")), encoding="utf-8")
                    pending.replace(sidecar)
                    pending = Path(temp) / "export.json"
                    pending.write_text(json.dumps(saved), encoding="utf-8")
                    pending.replace(final / "export.json")
            if not (output / entry["cameras_file"]).is_file():
                raise ValueError(f"Completed episode is missing its camera sidecar: {final}")
            yield entry
            continue
        with tempfile.TemporaryDirectory(dir=output, prefix=".episode-") as tmp:
            work = Path(tmp) / "ready"
            work.mkdir()
            entry = export_episode(root, task, index, int(row["length"]), info, modality, labels,
                                   work, final, output, args.query_stride)
            entry.update(source_dataset=str(source), subset_seed=args.subset_seed, source_revision=REV)
            (work / "export.json").write_text(json.dumps(dict(identity=identity, entry=entry)), encoding="utf-8")
            work.rename(final)
        yield entry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="One extracted official LeRobot directory")
    source.add_argument("--collection-root", type=Path, help="External root populated by download_robocasa.py")
    source.add_argument("--raw-hdf5", type=Path, help="Raw RoboCasa HDF5 to render with the official converter")
    p.add_argument("--robocasa-source", type=Path, help="Pinned and installed upstream checkout for HDF5 conversion")
    p.add_argument("--allow-partial-collection", action="store_true", help="Permit a collection with fewer than 300 tasks")
    p.add_argument("--task", help="Official registry task name, for a single task")
    p.add_argument("--episode", type=int, action="append", help="Select specific original episode IDs from the subset")
    p.add_argument("--subset-seed", type=int, default=0, help="Official GR00T 100_demos subset seed (default 0)")
    p.add_argument("--query-stride", type=int, default=16, help="Native control steps between action queries")
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--output-manifest", type=Path, required=True)
    args = p.parse_args()
    if args.query_stride < 1:
        p.error("--query-stride must be positive")
    output = args.output_root.resolve()
    dest = args.output_manifest.resolve()
    code = Path(__file__).resolve().parents[1]
    if output.is_relative_to(code) or dest.is_relative_to(code):
        p.error("Choose external paths for exported episodes and manifest")
    if dest.exists():
        raise FileExistsError(f"Use a new output manifest: {dest}")
    output.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".manifest-") as temp:
        pending = Path(temp) / "manifest.json"
        count = 0
        with inputs(args, output) as datasets, pending.open("w", encoding="utf-8") as stream:
            stream.write("[")
            for task, root, source in datasets:
                for entry in export_task(task, root, source, output, args):
                    if count:
                        stream.write(",\n")
                    json.dump(entry, stream, separators=(",", ":"))
                    count += 1
            stream.write("]\n")
        if not count:
            raise ValueError("No eligible demonstrations")
        if os.name == "nt":
            pending.rename(dest)
        else:
            os.link(pending, dest)
    print(f"Exported {count} demonstrations to {dest}")


if __name__ == "__main__":
    main()
