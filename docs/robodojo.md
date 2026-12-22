# RoboDojo XR-1 training and evaluation

## Exact upstream interface

Install the official RoboDojo/XPolicyLab simulator and the Xiaomi-Robotics-1 policy in your environment. The source tree must include `XPolicyLab/policy/Xiaomi_Robotics_1/xiaomi_robotics_1/xr1`. The adapter loads the XR-1 checkpoint through its own `mibot.server.deploy.load_model` and reads `mean/std/q01/q99/action_length` from that checkpoint's `config.py`. `NativeTrajectoryReader` reuses the official action-part layout, EE-relative rotation/translation transform, gripper/waist deltas, 60-D action composition, 60-D joint-state composition and quantile normalization.

The official policy stores trajectories as JSON records. Each record carries `num_frames`, an `instruction` and nested `proprios`/`actions`. The reader expects left/right EE positions, rotation matrices, gripper positions and six or seven arm joints; waist position and base velocity are also mapped into their official padded fields. A query at frame `t` derives up to 30 future commands in the frame of reference at `t`. A short final chunk repeats its last valid target and sets the action mask to zero for padded rows. Thus state and action both retain native 60-D layouts.

Training examples also require the three camera streams that belong to each trajectory. The manifest references one RGB file path per camera per frame; path lists must align exactly with `num_frames`. `prepare_robodojo.py` samples four causal frames at offsets 6, 4, 2, and 0, resizes them with the official XR-1 32-pixel grid and 160,000-pixel limit, and tokenizes three labeled camera videos with the selected instruction. The cache stores only processor tensors and action/state targets. It does not store image files themselves.

## Prepare data

First create frozen DINOv2 visual features and UVD boundaries for each trajectory with the common `extract_features.py` entrypoint. Export the contextual instruction vector from the native XR-1 language encoder as a finite `[2560]` NPY. These are external, aligned per-trajectory inputs; every cache must contain exactly `N` rows for an `N`-frame JSON record. Use the actual task/split assignment in the external manifest. Keep Open trajectories in evaluation only.

The input manifest is a JSON list with one row per complete trajectory:

```json
{
  "id": "long_task_001",
  "task": "task_name",
  "split": "train",
  "trajectory_json": "external/trajectory.json",
  "instruction": "Full task instruction",
  "image_keys": ["cam_head", "cam_left_wrist", "cam_right_wrist"],
  "camera_frames": {
    "cam_head": ["rgb/head/frame_000000.png", "..."],
    "cam_left_wrist": ["rgb/left/frame_000000.png", "..."],
    "cam_right_wrist": ["rgb/right/frame_000000.png", "..."]
  },
  "visual_features_npz": "features/trajectory.npz",
  "language_npy": "features/instruction.npy"
}
```

Each camera list above is schematic: provide an actual path for every frame. Paths may be absolute or relative to the input manifest directory. `visual_features_npz` must contain `visual[N,1536]` and `boundaries` with strictly increasing UVD indices covering 0 through `N-1`; `language_npy` must contain the native pooled instruction `[2560]`. Optional `timestamps[N]` can be included in the manifest row; otherwise control timestamps are generated at 25 Hz. IDs become output filenames and must be unique simple names.

```bash
python scripts/prepare_robodojo.py \
  --manifest robodojo_trajectories.json \
  --checkpoint "$XR1_CHECKPOINT_DIR" \
  --processor "$XR1_PROCESSOR" \
  --policy-root "$XPOLICYLAB_POLICY_XR1" \
  --data-root "$ROBODOJO_CACHE" \
  --output-manifest "$ROBODOJO_CACHE/manifest.json" \
  --control-hz 25 --query-stride 30 --device cuda
```

The exporter writes an episode NPZ with timestamps, frozen visual features, raw 60-D proprioception, normalized 60-D **executed** action history, language embedding, UVD boundaries and query indices. It also writes a processor cache for each query, computes state/effect statistics from rows already marked `train`, and writes `statistics.json` plus the ready manifest. It preserves manifest split assignments; keep Open trajectories marked for evaluation and never put them in `train`. Exported tensors and caches stay in the external data root, not the source package. Use a new output root for each export; existing episode/cache/manifest/statistics files are never overwritten.

Executed history includes only the two arms and grippers actually dispatched by the pinned upstream simulator adapter (coordinates `0:7` and `8:15`); other fields are zero. Native action-training targets retain their upstream layout and mask. The native quantile normalizer receives the same shape as its stored statistics, including singleton axes. The dense exporter requires a regular 25 Hz control stream: custom timestamps may have any absolute start but every interval must be 0.04 seconds within 1e-5 seconds. Nonuniform rows are rejected because this format cannot reconstruct missing commands. Such telemetry requires a separately aligned complete command timeline; observation loss must not silently extend an earlier command. Online ATM still uses actual observation timestamps.

For training, configure the native checkpoint loader and its policy root in the RoboDojo training config:

```json
{
  "native_loader": "tempolam.robodojo:load_robodojo_bridge",
  "native_loader_kwargs": {"policy_root": "PATH_TO_XPOLICYLAB_POLICY_XR1"}
}
```

The `Episode` loader reads the cached processor tensors to the training device; `XR1Bridge` casts floating inputs to the native model dtype while retaining integer token IDs. Use the official Long/other included train and validation split manifest from the experiment protocol. Do not regenerate a task-random split over Open evaluation trajectories. Then run the shared trainer:

```bash
python scripts/train.py --config configs/robodojo_full.json --manifest "$ROBODOJO_CACHE/manifest.json" --data-root "$ROBODOJO_CACHE" --statistics "$ROBODOJO_CACHE/statistics.json" --xr1-checkpoint "$XR1_CHECKPOINT_DIR" --epochs "$MAX_EPOCHS" --output runs/robodojo
```

Set `native_loader` and `native_loader_kwargs.policy_root` in the config as above. Training uses the shared joint objective and a common fixed maximum budget, selecting the best validation action-loss checkpoint. The historical maximum update count requires the original run record.

## Evaluation

Add the plugin in `integrations/robodojo/` to the official XPolicyLab checkout, then launch the official single-environment evaluator with `policy_name=TempoLAM` and the example deployment configuration. The callback is `eval_one_episode(TASK_ENV, model_client)`. It calls `reset`, `update_obs`, `get_action`, and `record_executed` around official `take_action`/`get_obs` calls. The model inherits the upstream XR-1 conversion that maps relative EE deltas back to absolute simulator poses; collect success and Score directly from the official evaluator. Score is represented in `[0,1]` by the inspected evaluator; multiply by 100 once for the paper table.

The three-camera names and camera-to-feature mapping remain configuration inputs. The official implementation requires a single-environment rollout; this adapter has not been validated with a real checkpoint, GPU, or Isaac simulator. CPU synthetic tests check target shapes, action masks, history sampling and processor batch construction only.

## Launch the official evaluation chain

Install the policy and simulator environments separately as described in [installation.md](installation.md). Copy `configs/robodojo_deploy.example.json` to an external working directory and fill the task, environment, checkpoint, processor and DINO paths. The three camera streams remain explicit upstream observation interfaces. The simulator assets and trained weights are not distributed here.

```bash
python scripts/run_robodojo.py --robodojo-root "$ROBODOJO_ROOT" --config "$DEPLOY_CONFIG" --stage install-plugin
python scripts/run_robodojo.py --robodojo-root "$ROBODOJO_ROOT" --config "$DEPLOY_CONFIG" --stage policy-server --python "$POLICY_PYTHON" --device-id 0
```

With the policy server running, start the evaluator in a second terminal:

```bash
python scripts/run_robodojo.py --robodojo-root "$ROBODOJO_ROOT" --config "$DEPLOY_CONFIG" --stage evaluate --python "$SIMULATOR_PYTHON" --device-id 0
```

Add `--dry-run` to inspect each command. The launcher preserves the upstream single-environment callback and result writer; it does not substitute a custom success criterion. Reuse the same externally frozen evaluation tasks and seeds for both methods. The plugin installer refuses to overwrite an existing plugin. Use one consistent deployment configuration for installation and both launch stages.

Training and online deployment both select four frames at control-step offsets 6, 4, 2 and 0. The 25 Hz sampling clock spans 0.24 seconds.
