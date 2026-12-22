"""Translate the official RoboCasa365 LeRobot samples into XR-1 native coordinates."""
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image

from tempolam.native_inputs import ROBOCASA_CAMERAS


STATE_FIELDS = (("end_effector_position_relative", 3), ("end_effector_rotation_relative", 4),
                ("gripper_qpos", 2), ("base_position", 3), ("base_rotation", 4))
ACTION_FIELDS = (("end_effector_position", 3), ("end_effector_rotation", 3),
                 ("gripper_close", 1), ("base_motion", 4), ("control_mode", 1))


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def selected_episodes(metadata, requested, seed):
    ids = [int(e["episode_index"]) for e in metadata]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Expected a nonempty set of unique source episode IDs")
    shuffled = ids.copy()
    random.Random(seed).shuffle(shuffled)
    official = set(shuffled[:100])
    chosen = official if requested is None else set(requested)
    if not chosen or not chosen <= official:
        raise ValueError("Requested episode is outside the selected official 100_demos subset")
    return [e for e in metadata if int(e["episode_index"]) in chosen]


def components(array, modality, group, fields, source):
    array = np.asarray(array, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != sum(width for _, width in fields) or not np.isfinite(array).all():
        raise ValueError(f"Invalid official {source} dimensions or values")
    used = []
    values = []
    for key, width in fields:
        spec = modality[group][key]
        start, end = spec["start"], spec["end"]
        if (spec["original_key"] != source or not 0 <= start < end <= array.shape[1]
                or end - start != width):
            raise ValueError(f"Unexpected modality definition for {group}.{key}")
        used.extend(range(start, end))
        values.append(array[:, start:end])
    if sorted(used) != list(range(array.shape[1])):
        raise ValueError(f"Overlapping or incomplete {source} modality slices")
    return values


def axis_angle(quaternions):
    # Same XYZW hemisphere and near-zero rules as XR-1 observation_to_state.
    norm = np.linalg.norm(quaternions, axis=1, keepdims=True)
    q = quaternions / np.where(norm < 1e-12, 1, norm)
    q = np.where(q[:, 3:4] < 0, -q, q)
    sin_half = np.linalg.norm(q[:, :3], axis=1, keepdims=True)
    angle = 2 * np.arctan2(sin_half, np.clip(q[:, 3:4], -1, 1))
    return np.where((norm < 1e-12) | (sin_half < 1e-12), 0,
                    q[:, :3] / np.maximum(sin_half, 1e-12) * angle)


def native_arrays(state, action, modality):
    ee, rotation, gripper, base, base_rotation = components(
        state, modality, "state", STATE_FIELDS, "observation.state")
    cmd = components(action, modality, "action", ACTION_FIELDS, "action")
    if len(state) != len(action):
        raise ValueError("State and command counts differ")
    proprio = np.zeros((len(ee), 60), dtype=np.float32)
    proprio[:, :14] = np.column_stack((ee, axis_angle(rotation), gripper, base, axis_angle(base_rotation)))
    commands = np.zeros_like(proprio)
    commands[:, :12] = np.column_stack(cmd)
    return proprio, commands


def dataset_path(root, template, **fields):
    path = (root / template.format(**fields)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Dataset path escapes dataset root")
    return path


def decode_view(video, destination, times):
    import av
    destination.mkdir()
    with av.open(str(video)) as container:
        if len(container.streams.video) != 1:
            raise ValueError(f"Expected one RGB video stream in {video}")
        stream = container.streams.video[0]
        count = 0
        first = None
        for frame in container.decode(stream):
            if count >= len(times) or frame.pts is None:
                raise ValueError(f"Invalid frame count or missing presentation timestamp in {video}")
            timestamp = float(frame.pts * frame.time_base)
            if first is None:
                first = timestamp
            if abs((timestamp-first) - (times[count]-times[0])) > .0025:
                raise ValueError(f"Video/control timestamp mismatch in {video}, frame {count}")
            Image.fromarray(frame.to_ndarray(format="rgb24")).save(destination / f"{count:06d}.png")
            count += 1
        if count != len(times):
            raise ValueError(f"Video/control length mismatch in {video}: {count} vs {len(times)}")


def integer_column(values, n, name):
    values = np.asarray(values)
    if values.shape not in ((n,), (n, 1)) or values.dtype.kind not in "iu":
        raise ValueError(f"Invalid {name} column")
    return values.reshape(-1)


def export_episode(root, task, index, length, info, modality, labels, work, final, output_root, stride):
    import pyarrow.parquet as pq
    selectors = dict(episode_index=index, episode_chunk=index // int(info["chunks_size"]))
    parquet = dataset_path(root, info["data_path"], **selectors)
    columns = ["episode_index", "frame_index", "timestamp", "observation.state", "action",
               "annotation.human.task_description", "annotation.human.task_name"]
    data = pq.read_table(parquet, columns=columns).to_pydict()
    n = len(data["timestamp"])
    if n != length or n < 2:
        raise ValueError(f"Unexpected episode length in {parquet}")
    if (np.any(integer_column(data["episode_index"], n, "episode_index") != index) or
            not np.array_equal(integer_column(data["frame_index"], n, "frame_index"), np.arange(n))):
        raise ValueError(f"Invalid episode identity or frame order in {parquet}")
    times = np.asarray(data["timestamp"], dtype=np.float64).reshape(-1)
    if times.shape != (n,) or not np.isfinite(times).all() or not np.allclose(np.diff(times), .05, atol=.0001, rtol=0):
        raise ValueError("Expected the official 20 Hz timestamp sequence")
    language_ids = np.unique(integer_column(data[columns[-2]], n, columns[-2]))
    task_ids = np.unique(integer_column(data[columns[-1]], n, columns[-1]))
    if len(task_ids) != 1 or labels[int(task_ids[0])] != task or len(language_ids) != 1:
        raise ValueError("Expected one matching task name and one full instruction per episode")
    instruction = labels[int(language_ids[0])]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Missing full-task language")
    state, commands = native_arrays(data["observation.state"], data["action"], modality)
    np.savez_compressed(work / "telemetry.npz", timestamps=times, proprio=state, raw_commands=commands,
                        query_indices=np.arange(0, n-1, stride, dtype=np.int64))
    cameras = {}
    paths = final.relative_to(output_root)
    for native_key, _ in ROBOCASA_CAMERAS:
        camera = native_key.removeprefix("video.")
        source_key = modality["video"][camera]["original_key"]
        if source_key != "observation.images." + camera:
            raise ValueError(f"Unrecognized physical camera mapping for {camera}")
        video = dataset_path(root, info["video_path"], video_key=source_key, **selectors)
        decode_view(video, work / camera, times)
        cameras[native_key] = [(paths / camera / f"{j:06d}.png").as_posix() for j in range(n)]
    (work / "cameras.json").write_text(json.dumps(cameras, separators=(",", ":")), encoding="utf-8")
    primary = cameras["video.robot0_agentview_right"]
    (work / "frames.json").write_text(json.dumps([str(output_root / p) for p in primary]), encoding="utf-8")
    return dict(id=final.name, task=task, instruction=instruction, artifact_root=str(output_root),
                frames=(paths / "frames.json").as_posix(), telemetry=(paths / "telemetry.npz").as_posix(),
                cameras_file=(paths / "cameras.json").as_posix(), source_episode_id=index,
                source_control_rows=n, supervised_transitions=n-1)
