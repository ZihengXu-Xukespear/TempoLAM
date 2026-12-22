# Prepare RoboCasa365 Human300

The public Human300 distribution contains per-task LeRobot v2.1 archives with Parquet, three RGB videos and task metadata. The download command uses the RoboCasa commit in `environment/upstreams.json`, checks the two small metadata file hashes and selects the official `pretrain300` roster. Source HDF5 recordings can also enter through RoboCasa's official renderer. [Using RoboCasa datasets](https://robocasa.ai/docs/build/html/datasets/using_datasets.html) · [Creating datasets](https://robocasa.ai/docs/build/html/use_cases/creating_datasets.html)

Use Python 3.12, install the code package, and install the data readers in your preparation environment.

```sh
python -m pip install -e .
python -m pip install pyarrow==19.0.1 av==14.2.0 Pillow
```

## Download and export

Use server paths with space for compressed archives, extracted videos and decoded PNGs. Download planning reads only the two small official metadata files. To plan offline, supply `--robocasa-source /srv/upstream/robocasa` pointing at the pinned source. The optional `--tasks CloseDrawer DeliverStraw` selects named tasks. With GUI or shell invocation, keep data outside the code directory.

```sh
python scripts/download_robocasa.py --output-root /srv/data/human300
python scripts/download_robocasa.py --output-root /srv/data/human300 --execute
python scripts/export_robocasa.py --collection-root /srv/data/human300 \
  --output-root /srv/temporal/robocasa --output-manifest /srv/temporal/robocasa/raw.json
```

Collection export gathers completed downloads in this root. The collection export checks for all 300 tasks. For a deliberately smaller collection, pass `--allow-partial-collection`. Each selected task contributes 100 demonstrations. The pinned RoboCasa loader shuffles source IDs in metadata order with subset seed 0 and keeps 100 when an archive has extra episodes. The 70/30 train/validation split occurs later. A single-task export also accepts a smaller source, useful for inspecting new recordings or testing the conversion. An existing task archive from the upstream downloader can be exported directly.

```sh
python scripts/export_robocasa.py --dataset /srv/data/CloseDrawer/lerobot --task CloseDrawer \
  --output-root /srv/temporal/one --output-manifest /srv/temporal/one/raw.json
```

For an original HDF5 recording, first install the pinned RoboCasa simulator, its assets, LeRobot dependencies and a working rendering backend as specified by that release. This mode invokes the official converter in the same Python environment. It links the original HDF5 into an isolated work directory and renders all three views from simulator states, then exports the resulting LeRobot dataset. Symlink support or same-filesystem hardlink support is required. Original siblings are preserved. [Official HDF5 converter](https://github.com/robocasa/robocasa/blob/7bfc60c9d26c02506d4265cbe0e86b35e6e25d42/robocasa/scripts/dataset_scripts/convert_hdf5_lerobot.py)

```sh
python scripts/export_robocasa.py --raw-hdf5 /srv/recordings/CloseDrawer/demo.hdf5 \
  --robocasa-source /srv/upstream/robocasa --task CloseDrawer \
  --output-root /srv/temporal/from_hdf5 --output-manifest /srv/temporal/from_hdf5/raw.json
```

## Training handoff

The raw manifest is a JSON array with one entry per trajectory. Each entry includes a stable ID, registry task name, full instruction, source episode ID, artifact root, primary-view frame list, telemetry NPZ and `cameras_file`, a path to this trajectory’s camera JSON. The sidecar maps the three physical `video.robot0_…` keys to ordered frame-path arrays. Resolve `frames`, `telemetry`, `cameras_file` and each frame path in the camera sidecar relative to the configured raw root. The referenced frames JSON contains absolute right-view paths for the feature extractor. Keep the export under its original mount point when using these paths. The collection manifest stores one small reference row per trajectory; frame names live in per-trajectory files. Collection export streams the manifest episode by episode. If interrupted, repeat the same command. Completed episodes with matching source identity and recipe are reused. Choose a fresh manifest path if a completed manifest already exists.

Telemetry contains original 20 Hz timestamps, `proprio[N,60]`, unnormalized `raw_commands[N,60]`, and nonterminal `query_indices` (default stride 16 control steps). The last recorded pre-command observation has no recorded successor in the standard dataset. All N raw commands are retained, and the existing training loader can supervise N−1 intervals with observed endpoints. Downstream the nominal observation stride is 2 (10 Hz). Native command targets retain 20 Hz. Supply the resulting raw manifest to the RoboCasa pipeline configuration.

The state conversion uses the embedded modality slices, relative end-effector position and XYZW-to-axis-angle rotation, gripper joint positions, base position and base axis-angle rotation. These form 14 active state coordinates followed by zero padding. Native actions are end-effector translation, rotation, gripper, four base-motion values, and control mode, followed by 48 zeros. The exporter checks the three physical camera identities and their frame counts and presentation timestamps. It uses the full-task `annotation.human.task_description`; subtask labels, simulator state and rewards never enter exported policy inputs. [Official modality layout](https://github.com/robocasa/robocasa/blob/7bfc60c9d26c02506d4265cbe0e86b35e6e25d42/robocasa/models/assets/groot_dataset_assets/PandaOmron_modality.json) · [RoboCasa action order](https://github.com/robocasa/robocasa/blob/7bfc60c9d26c02506d4265cbe0e86b35e6e25d42/robocasa/utils/env_utils.py#L142-L153) · [XR-1 state packing](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1/blob/0dd7aef8dc87296246aae812a1f59ccb708e5546/eval_robocasa365/entry.py#L38-L72) · [Official episode selection](https://github.com/robocasa/robocasa/blob/7bfc60c9d26c02506d4265cbe0e86b35e6e25d42/robocasa/utils/groot_utils/groot_dataset.py#L101-L134)
