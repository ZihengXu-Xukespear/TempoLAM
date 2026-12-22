"""Public RoboDojo ARX X5 simulation demonstrations in the XR-1 frame convention."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path


DATASET = "RoboDojo-Benchmark/RoboDojo"
REVISION = "0e0739f55524af015344a2b31e791cb3486d589d"
XPOLICYLAB_REVISION = "5d0be1499634d3176258c8f2e31f5fe816497b0a"
DECODER_SHA256 = "593b72c64b5a897f2388e6a937d08ff4fc22b51af3bc0a8a0d2b221c235020bd"
GROUPS = {
    "Generalize": (
        "stack_bowls", "push_T", "pack_objects_into_box", "fold_clothes",
        "hang_mugs", "sweep_blocks", "pour_liquid_into_cup", "make_toast",
        "arrange_largest_number", "sort_nesting_dolls_by_size",
        "store_laptop_and_headphones", "stack_blocks",
    ),
    "Precision": (
        "fasten_screws", "plug_in_charger", "insert_tubes", "pour_balls_into_vase",
        "play_Xylophone", "deposit_coin", "insert_key", "build_tower",
    ),
    "Long-Horizon": (
        "fill_pen_holder", "classify_objects", "put_bottles_into_dustbin",
        "play_tic_tac_toe", "fill_egg_holder", "organize_table", "make_kong",
        "play_stacking_toy",
    ),
}
TASK_GROUP = {task: group for group, members in GROUPS.items() for task in members}
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def external_output(path, package_root=None):
    target = Path(path).resolve()
    root = Path(package_root).resolve() if package_root is not None else Path(__file__).resolve().parent
    if package_root is None and root.parent.name == "src":
        root = root.parent.parent
    if target.is_relative_to(root):
        raise ValueError("Place generated data outside the TempoLAM source package")
    return target

def selection(tasks=None, episodes_per_task=100):
    names = sorted(TASK_GROUP if tasks is None else tasks)
    if not names or len(set(names)) != len(names) or set(names) - TASK_GROUP.keys():
        raise ValueError("Select unique tasks from the published 28-task simulation roster")
    if not 1 <= episodes_per_task <= 100:
        raise ValueError("episodes-per-task must be in [1, 100]")
    return names, ("full" if len(names) == 28 and episodes_per_task == 100 else "subset")


def source_name(task, episode):
    return f"{task}/arx_x5/data/episode_{episode:07d}.hdf5"


@lru_cache(maxsize=1)
def image_decoder(checkout):
    """Import the upstream format-aware RGB decoder from the selected checkout."""
    root = Path(checkout).resolve()
    source = root / "utils" / "process_data.py"
    if hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != DECODER_SHA256:
        raise ValueError(f"Expected the XPolicyLab RGB decoder from {XPOLICYLAB_REVISION}")
    sys.path.insert(0, str(root))
    module = importlib.import_module("XPolicyLab.utils.process_data")
    if Path(module.__file__).resolve() != source:
        raise ValueError("The imported XPolicyLab decoder is outside the selected checkout")
    return module.decode_image_bit


def _field(handle, name, frames, width=None):
    import numpy as np

    value = np.asarray(handle[name], dtype=np.float64)
    if value.ndim == 1:
        value = value[:, None]
    if (value.ndim != 2 or len(value) != frames or value.shape[1] == 0
            or (width is not None and value.shape[1] != width)
            or not np.isfinite(value).all()):
        raise ValueError(f"Invalid numeric field {name}: {value.shape}")
    return value


def _ee_fields(poses):
    import numpy as np
    from scipy.spatial.transform import Rotation

    # XR-1 uses the simulation's right-multiplied local axis change: R @ P.
    basis = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float64)
    xyzw = poses[:, [4, 5, 6, 3]].copy()
    # The official converter maps a zero quaternion to the identity rotation.
    xyzw[(xyzw == 0).all(axis=1)] = (0, 0, 0, 1)
    converted = Rotation.from_quat(xyzw).as_matrix() @ basis
    return poses[:, :3].tolist(), converted.reshape(-1, 9).tolist()


def _trajectory(handle, frames):

    prop = {"waist_pos": [[0.0] for _ in range(frames)]}
    act = {"waist_pos": prop["waist_pos"], "base_vel": [[0.0, 0.0, 0.0] for _ in range(frames)]}
    recorded = all(f"action/{side}_ee_poses" in handle for side in ("left", "right"))
    for arm in ("left", "right"):
        pose_key = f"{arm}_ee_poses"
        poses = _field(handle, "state/" + pose_key, frames, 7)
        pos_key, rot_key = f"{arm}_ee_pos", f"{arm}_ee_rotm"
        prop[pos_key], prop[rot_key] = _ee_fields(poses)
        if recorded:
            targets = _field(handle, "action/" + pose_key, frames, 7)
            act[pos_key], act[rot_key] = _ee_fields(targets)
        else:
            for key in (pos_key, rot_key):
                act[key] = prop[key][1:] + prop[key][-1:]
        grip = f"{arm}_ee_joint_states"
        prop[f"{arm}_gripper_pos"] = _field(handle, "state/" + grip, frames, 1).tolist()
        act[f"{arm}_gripper_pos"] = _field(handle, "action/" + grip, frames, 1).tolist()
        joints = _field(handle, f"state/{arm}_arm_joint_states", frames)
        if not 1 <= joints.shape[1] <= 7:
            raise ValueError(f"{arm} arm exceeds the native seven-joint layout")
        prop[f"{arm}_arm_joint"] = joints.tolist()
    return {"num_frames": frames, "proprios": prop, "actions": act}


def export_episode(source, episode_dir, output_root, rel, checkout):
    """Write directly decoded, lossless camera frames and the native numeric JSON."""
    import h5py
    import numpy as np
    from PIL import Image

    decoder = None
    with h5py.File(source, "r") as handle:
        fps = float(handle["additional_info/frequency"][()])
        if fps != 25.0:
            raise ValueError(f"{source} declares {fps} Hz; the RoboDojo training recipe requires 25 Hz")
        instruction = handle["instruction"][()]
        if isinstance(instruction, (bytes, np.bytes_)):
            instruction = instruction.decode("utf-8")
        if not isinstance(instruction, str) or not instruction.strip().rstrip("."):
            raise ValueError(f"{source} has no task instruction")
        instruction = instruction.strip().rstrip(".") + "."
        frames = len(handle["state/left_ee_poses"])
        if frames < 2:
            raise ValueError("A demonstration needs at least two time steps")
        trajectory = _trajectory(handle, frames)
        camera_frames = {}
        for camera in CAMERAS:
            colors = handle[f"vision/{camera}/colors"]
            if len(colors) != frames:
                raise ValueError(f"Unaligned {camera} stream in {source}")
            folder = episode_dir / camera
            folder.mkdir()
            paths = []
            for index in range(frames):
                raw = colors[index]
                if isinstance(raw, np.ndarray) and raw.ndim == 3 and raw.dtype == np.uint8:
                    rgb = raw  # Upstream's pass-through case for already decoded RGB.
                else:
                    if decoder is None:
                        decoder = image_decoder(checkout)
                    rgb = decoder(raw)
                if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                    raise ValueError(f"Invalid RGB at {source}:{camera}:{index}")
                filename = f"{index:06d}.png"
                Image.fromarray(rgb).save(folder / filename, compress_level=1)
                paths.append((rel / camera / filename).as_posix())
            camera_frames[camera] = paths
    (episode_dir / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
    (episode_dir / "camera_frames.json").write_text(json.dumps(camera_frames), encoding="utf-8")
    primary = [str(output_root / path) for path in camera_frames["cam_head"]]
    (episode_dir / "frames.json").write_text(json.dumps(primary), encoding="utf-8")
    return {
        "instruction": instruction, "frames": (rel / "frames.json").as_posix(),
        "trajectory_json": (rel / "trajectory.json").as_posix(),
        "image_keys": list(CAMERAS), "camera_frames_file": (rel / "camera_frames.json").as_posix(),
    }


def export_dataset(source_root, output_root, checkout, tasks=None, episodes_per_task=100):
    from .data import split_trajectories

    names, scope = selection(tasks, episodes_per_task)
    if episodes_per_task < 2:
        raise ValueError("Export at least two demonstrations per task to populate train and val")
    source_root, output_root = Path(source_root).resolve(), external_output(output_root)
    paths = [(task, i, source_root / source_name(task, i)) for task in names
             for i in range(episodes_per_task)]
    for _, _, path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    # Allocate on the canonical task order so selecting a task subset does not
    # change its split when the same number of episodes per task is requested.
    canonical = [{"id": f"{task}_{i:07d}", "task": task} for task in sorted(TASK_GROUP)
                 for i in range(episodes_per_task)]
    splits = {r["id"]: r["split"] for r in split_trajectories(canonical, 42, 0.7)}
    if output_root.exists():
        raise FileExistsError(f"Use a new export directory: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".robodojo-", dir=output_root.parent) as temp:
        stage = Path(temp) / "export"
        stage.mkdir()
        rows = []
        for task, i, source in paths:
            episode = f"{task}_{i:07d}"
            rel = Path("episodes") / episode
            dest = stage / rel
            dest.mkdir(parents=True)
            row = export_episode(source, dest, output_root, rel, checkout)
            rows.append(dict(id=episode, task=task, group=TASK_GROUP[task], split=splits[episode],
                             selection=scope, source_hdf5=str(source), **row))
        (stage / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        os.rename(stage, output_root)
    return rows
