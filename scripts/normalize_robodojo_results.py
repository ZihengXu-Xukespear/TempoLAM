"""Match pinned RoboDojo _result.json details to a frozen layout plan."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re


def read_json(path):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"Duplicate JSON key {key!r} in {path}")
            obj[key] = value
        return obj
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def component(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Expected a simple path component, received {value!r}")
    return value


def plan_groups(plan, smoke=False):
    if not isinstance(plan, list) or not plan:
        raise ValueError("Expected nonempty episode plan")
    groups = defaultdict(dict)
    ids, task_groups = set(), {}
    counts = Counter()
    for row in plan:
        episode, task, group = row["id"], component(row["task"]), row["group"]
        if not isinstance(episode, str) or not episode or episode in ids:
            raise ValueError(f"Missing or duplicate episode ID {episode!r}")
        ids.add(episode)
        if group not in {"Precision", "Long-Horizon", "Open", "Generalize"} or task_groups.setdefault(task, group) != group:
            raise ValueError(f"Unknown or conflicting group for {task!r}")
        scene = row.get("scene")
        if group == "Generalize":
            if scene not in {"standard", "randomized"} or task.endswith("_random"):
                raise ValueError("Use the base task and an explicit Generalize scene")
        elif scene is not None:
            raise ValueError("Only Generalize uses paired scene labels")
        official = task + "_random" if scene == "randomized" else task
        seed, layout = row["seed"], row["layout_id"]
        if type(seed) is not int or type(layout) is not int or min(seed, layout) < 0:
            raise ValueError("seed and layout_id must be nonnegative integers")
        by_layout = groups[official, seed]
        if layout in by_layout:
            raise ValueError(f"Repeated official layout {official}/{seed}/{layout}")
        by_layout[layout] = row
        counts[task, scene] += 1
    if not smoke:
        for task, group in task_groups.items():
            scenes = {"standard": 25, "randomized": 25} if group == "Generalize" else {None: 50}
            if any(counts[task, scene] != n for scene, n in scenes.items()):
                raise ValueError(f"Incomplete 50-episode cohort for {task}. Use --smoke for a diagnostic plan.")
    return groups


def weight_identity(cfg):
    model = Path(cfg["model_dir"])
    if not model.is_absolute():
        raise ValueError("Use an absolute model_dir containing the official config.py")
    files = {"native_config": model / "config.py",
             "native_weights": model / "last.ckpt/checkpoint/mp_rank_00_model_states.pt"}
    if cfg.get("variant", "full") != "native" and not cfg.get("tempolam_checkpoint"):
        raise ValueError("TempoLAM deployment requires tempolam_checkpoint")
    for key in ("tempolam_checkpoint", "finetuned_checkpoint", "dinov2_weights", "instruction_embeddings"):
        if isinstance(cfg.get(key), str) and cfg[key]:
            path = Path(cfg[key])
            if not path.is_absolute():
                raise ValueError(f"{key} must use an absolute path")
            files[key] = path
    return {name: sha(path) for name, path in files.items()}


def detail_rows(result, planned):
    details = result["details"]
    if not isinstance(details, dict) or type(result["eval_time"]) is not int or result["eval_time"] != len(planned) or len(details) != len(planned):
        raise ValueError("Official completed count or detail count differs from the plan")
    if set(details) != {str(i) for i in range(len(planned))}:
        raise ValueError("Official episode indices are incomplete or duplicated")
    matched = {}
    for idx, detail in details.items():
        layout, success, score = detail["layout_id"], detail["success"], detail["score"]
        if type(layout) is not int or layout not in planned or layout in matched:
            raise ValueError(f"Unexpected or duplicate official layout {layout!r}")
        if type(success) is not bool or type(score) not in (int, float) or not 0 <= score <= 1 or (success and score != 1):
            raise ValueError("Invalid official per-episode Score or success")
        fields = {k: planned[layout][k] for k in ("id", "task", "group", "seed", "layout_id", "scene") if k in planned[layout]}
        matched[layout] = dict(fields, score=score, success=success, official_episode_index=int(idx))
    for key, values, factor in (("success_rate", "success", 1), ("score", "score", 100)):
        expected = factor * sum(row[values] for row in matched.values()) / len(matched)
        observed = result[key]
        if type(observed) not in (int, float) or not math.isclose(observed, expected, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError(f"Official {key} disagrees with its episode details")
    return matched.values()


def official_result(repo, official_task, env_name, seed, tag, run_id):
    return (Path(repo) / "eval_result/RoboDojo" / component(official_task) / "TempoLAM" /
            component(env_name) / f"{seed}_{component(tag)}" / component(run_id) / "_result.json")


def layout_identity(repo, task, env_name, seed, planned):
    folder = Path(repo) / "Assets/Eval_Layout/RoboDojo" / component(env_name) / str(seed)
    pattern = re.compile(re.escape(component(task)) + r"_(\d+)\.json")
    files = sorted((p for p in folder.iterdir() if pattern.fullmatch(p.name)),
                   key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
    if len({int(p.stem.rsplit("_", 1)[-1]) for p in files}) != len(files):
        raise ValueError(f"Ambiguous layout-file numbering for {task}/{seed}")
    selected = {}
    for idx, row in planned.items():
        if idx >= len(files):
            raise ValueError(f"Missing official layout {task}/{seed}/{idx}")
        path = files[idx]
        digest = sha(path)
        if "layout_sha256" in row and row["layout_sha256"] != digest:
            raise ValueError(f"Frozen layout differs at {path}")
        selected[str(idx)] = {"file": path.name, "sha256": digest}
    return selected


def check_planned_weights(plan, weights):
    for row in plan:
        if "weights_sha256" in row and row["weights_sha256"] != weights:
            raise ValueError(f"Frozen checkpoint identity differs for {row['id']}")


def normalize(plan_path, config_path, capture, repo, output):
    if sha(plan_path) != capture["plan_sha256"] or sha(config_path) != capture["config_sha256"]:
        raise ValueError("Plan or deployment identity changed")
    weights = weight_identity(read_json(config_path))
    if weights != capture["weights_sha256"]:
        raise ValueError("Checkpoint identity changed after launch")
    plan = read_json(plan_path)
    check_planned_weights(plan, weights)
    groups = plan_groups(plan, capture["smoke"])
    observed = {}
    for run in capture["runs"]:
        task, seed = run["official_task"], run["seed"]
        if (task, seed) not in groups or run.get("exit_code") != 0:
            raise ValueError(f"Unexpected, duplicate or incomplete invocation for {task}/{seed}")
        path = official_result(repo, task, capture["env_config_name"], seed, capture["additional_info"], run["run_id"])
        if sha(path) != run["official_result_sha256"]:
            raise ValueError(f"Official result changed at {path}")
        planned = groups.pop((task, seed))
        layouts = layout_identity(repo, task, capture["env_config_name"], seed, planned)
        if layouts != run["layouts"]:
            raise ValueError(f"Layout files changed after launch for {task}/{seed}")
        for row in detail_rows(read_json(path), planned):
            observed[row["id"]] = dict(row, official_task=task, run_id=run["run_id"],
                                        layout_sha256=layouts[str(row["layout_id"])]["sha256"], weights_sha256=weights)
    if groups:
        raise ValueError("Missing official invocations for the frozen plan")
    with Path(output).open("x", encoding="utf-8") as stream:
        for row in plan:
            stream.write(json.dumps(observed[row["id"]], sort_keys=True) + "\n")
    return len(observed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "config", "capture", "robodojo-root", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    normalize(args.plan, args.config, read_json(args.capture), args.robodojo_root, args.output)


if __name__ == "__main__":
    main()
