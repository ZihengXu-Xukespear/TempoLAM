# RoboDojo simulation data

The public HDF5 source is Hugging Face dataset `RoboDojo-Benchmark/RoboDojo`, revision `0e0739f55524af015344a2b31e791cb3486d589d`. The exporter accepts the benchmark's 12 Generalization, eight Precision, and eight Long-Horizon tasks. Its directory names preserve upper-case letters in `push_T` and `play_Xylophone`. Each task has exactly 100 files under `data/RoboDojo/<task>/arx_x5/data/`, numbered 0000000 through 0000099. The Open group is reserved for evaluation. [Official task catalog](https://robodojo-benchmark.com/doc/sim-tasks/) · [Pinned simulation HDF5 collection](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/0e0739f55524af015344a2b31e791cb3486d589d/data/RoboDojo)

## Download and export

Run these commands from the installed source package on the machine that stores the data. Install the data profile and RoboDojo policy profile described in [installation.md](installation.md). Use the XPolicyLab checkout at commit `5d0be1499634d3176258c8f2e31f5fe816497b0a`. The first command displays the full selection offline. The second downloads the same file set and can be rerun to reuse the Hugging Face cache. After all files are present, it writes a selection-specific JSON receipt containing the repository, commit, task names, number of files and local byte count. The full source is about 1.45 TB before image export. Choose an external output directory with room for the three lossless RGB streams.

```bash
python scripts/download_robodojo.py --output-root /data/download
python scripts/download_robodojo.py --output-root /data/download --execute
python scripts/export_robodojo.py \
  --source-root /data/download/data/RoboDojo \
  --xpolicylab-root /opt/XPolicyLab \
  --output-root /data/robodojo-raw
```

For a small run, append `--tasks stack_bowls --episodes-per-task 2` to both commands. The manifest identifies this as a subset. The exporter requires at least two episodes per selected task so that train and validation both exist. The complete selection assigns 70 training and 30 validation trajectories per task using seed 42, yielding 1,960 and 840. The reconstructed split is deterministic and the training pipeline preserves it. It does not identify the historical episode assignments. Existing export directories are protected. Failed preparation can be rerun against the same downloaded files and a new or absent export destination.

## Source fields

The three HDF5 camera groups are `vision/cam_head/colors`, `vision/cam_left_wrist/colors`, and `vision/cam_right_wrist/colors`, in that order. The head stream is also the DINO input. Encoded bytes go through the pinned official `decode_image_bit`, which recognizes both the legacy channel layout and marked JPEGs. The exporter saves decoded RGB as PNGs for the image-list training reader. This avoids another lossy video encoding pass. Frequency must be 25 Hz, and every camera, proprioceptive field and command sequence must have the same length. [Official decoder](https://github.com/XPolicyLab/XPolicyLab/blob/5d0be1499634d3176258c8f2e31f5fe816497b0a/utils/process_data.py)

The XR-1 reader's trajectory JSON stores positions in the source frame. For each arm, `state/*_ee_poses` supplies XYZ and a WXYZ quaternion. The exporter normalizes the quaternion and right-multiplies its rotation matrix by the official simulation axis transform. If both arms have recorded Cartesian actions in `action/*_ee_poses`, the exporter uses those targets at their original timestamps with the same axis transform; the pinned stack_bowls demonstration carries these fields. When the pair is unavailable, the official fallback uses the following proprioceptive pose with the last one repeated. `action/*_ee_joint_states` supplies the gripper targets directly. `state/*_arm_joint_states` and `state/*_ee_joint_states` supply arm and gripper observations. The stationary ARX X5 uses zero waist and base terms. The next stage applies the installed XR-1 checkpoint's normalization and constructs causal four-frame inputs and 30-step targets. [Pinned upstream field conversion](https://github.com/XPolicyLab/XPolicyLab/blob/5d0be1499634d3176258c8f2e31f5fe816497b0a/policy/Xiaomi_Robotics_1/xiaomi_robotics_1/xr1/scripts/process_data.py) · [Native preparation](robodojo.md)

## Training handoff

Set the training pipeline's raw manifest to `/data/robodojo-raw/manifest.json` and its raw root to `/data/robodojo-raw`. Each row contains `id`, `task`, `group`, `split`, `selection`, `instruction`, `frames`, `trajectory_json`, `image_keys`, and `camera_frames_file`. Each episode has its own camera-list JSON mapping camera names to lists of PNG paths, keeping frame-level paths out of the top-level manifest. Paths to these lists, the numeric JSON and the individual PNGs in the camera map are relative to the raw root. The primary-view JSON contains absolute paths in timestamp order. The data root stays at its export location during downstream processing. The feature stage adds `visual_features_npz` and the native-language stage adds `language_npy`; the enriched manifest feeds `scripts/prepare_robodojo.py`, which writes the ready training manifest and train-only statistics. Source provenance is available through each row's `source_hdf5` path.
