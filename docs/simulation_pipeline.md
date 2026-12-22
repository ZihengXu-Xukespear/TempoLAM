# Simulation download, preparation, training and evaluation

This delivery contains scripts and configuration templates for RoboCasa and RoboDojo. Public data, model weights, generated frames, caches, training states and result ledgers belong on external/server storage. It includes no hardware experiments or demonstration payloads. All paths in a pipeline JSON are resolved relative to that JSON file. Set `work_root` outside both the source package and the raw/model directories.

## 1. Install and obtain assets

Use the pinned policy environment from [installation.md](installation.md), and add `environment/requirements-data.txt` for dataset readers/downloads. RoboCasa uses the `xr1` profile; RoboDojo uses its separate `robodojo-policy` profile and simulator Python. The `data` profile may be added to either. Use the CUDA 12.8 policy environment for model training and inference. Dataset manifest and media preparation use host-side file operations.

```sh
python scripts/fetch_dependencies.py --destination /srv/tempolam/upstreams --names dinov2 robocasa robodojo
python scripts/download_models.py --output-root /srv/tempolam/models --names xr1-robocasa dinov2 --execute
# For RoboDojo:
python scripts/download_models.py --output-root /srv/tempolam/models --names xr1-robodojo robodojo-processor dinov2 --execute
```

Omit `--execute` on model/data downloaders to print their plans. Model downloads record the chosen public revision and observed file hashes. The RoboDojo checkpoint is under `xr1-robodojo/ckpt/RoboDojo/Xiaomi_Robotics_1/RoboDojo-sim-arx_x5-ee-0`; use that full directory as `xr1_checkpoint`. DINO requires its separately pinned source checkout. The native RoboCasa checkpoint includes its processor; RoboDojo uses the separately downloaded matching processor configuration/tokenizer.

The native RoboDojo constructor requires FlashAttention 2. The installer installs the pinned `flash-attn==2.8.3` without build isolation after PyTorch and Ninja; use a Linux CUDA build environment with the corresponding toolkit. Its websocket dependency is pinned to 15.0.1 for the official server/client APIs. The existing RoboDojo runtime passed a BF16 FlashAttention 2.8.3 kernel check on RTX 5090; its full policy/simulator integration was not run in this verification. The processor downloader also populates `models/hub-cache` with the small Qwen configuration addressed by the native constructor, verifies it against the pinned local configuration, and fails if they differ. Set `hub_cache` to that directory in the RoboDojo pipeline; child processes then use it with `HF_HUB_OFFLINE=1`. This cache step does not download Qwen model weights.

Follow the concrete [RoboCasa download/export commands](robocasa_data.md) or [RoboDojo download/export commands](robodojo_data.md). These produce a raw manifest and aligned frames/telemetry. The Human300 full collection selects 300 tasks with 100 demonstrations each using the official subset rule; RoboDojo selects only its 28 training tasks, excluding Open. Explicit subset exports remain subsets and are not reported as complete paper cohorts.

## 2. Configure and inspect the training chain

Copy `configs/pipeline_robocasa.example.json` or `configs/pipeline_robodojo.example.json` to the server working directory. Replace asset, source, raw manifest, training config and evaluation plan paths with real paths. The numerical execution settings in these templates are examples, not recovered historical experiment settings. The templates use `uvd_default.json`. If tuning UVD settings, use only training/validation data and freeze them before test evaluation.

```sh
python scripts/run_pipeline.py --config /srv/tempolam/pipeline.json
python scripts/run_pipeline.py --config /srv/tempolam/pipeline.json --through prepare
```

These commands print plans only. The stages are:

1. `prepare_features.py`: load DINO once, export per-trajectory visual vectors and UVD boundaries.
2. `prepare_language.py`: load the frozen native contextual encoder once, pool each distinct full-task instruction and save its vectors.
3. `prepare_training_data.py`: preserve complete explicit splits or assign unassigned trajectories 70/30 per task with seed 42, then assemble normalized episodes and native action caches. It computes statistics only from training trajectories. RoboCasa retains 20 Hz control rows with a separate 0.1-second visual clock. RoboDojo preserves its 25 Hz native mapping and 30-step chunks.
4. `train.py`: run joint training with validation and produce `last.pt`, `best.pt`, metrics and a training summary.
5. `calibrate_boundary.py`: for full/ECE-only variants, fit the threshold only on validation queries and save `calibrated.pt`. Missing positive boundaries fail this stage; no default threshold is substituted. ATM-only uses `best.pt` directly.
6. Evaluation: inject the selected checkpoint into each supplied inference configuration, run its frozen plan, and require a complete result summary. RoboDojo uses the [official server/client and result normalization chain](robodojo_evaluation.md).

The native pretrained baseline does not enter joint training with an entirely frozen model. Evaluate it through the native interface using the same externally frozen tasks and seeds. Ablations use separate work roots and their own training configs.

## 3. Execute when assets and compute are ready

```sh
python scripts/run_pipeline.py --config /srv/tempolam/pipeline.json --execute
# Explicitly stop after preparation, training, or calibration:
python scripts/run_pipeline.py --config /srv/tempolam/pipeline.json --execute --through calibrate
# Continue only completed matching stages:
python scripts/run_pipeline.py --config /srv/tempolam/pipeline.json --execute --resume
```

`pipeline_receipt.json` records each stage, command, failure and completion status. Reuse checks configuration/source/small-input hashes and streaming bulk-file path/size/mtime inventories; these bulk inventories are change detectors, not full data content hashes. External tracked policy/simulator source contents are also bound to the receipt. Camera path arrays are stored in per-trajectory sidecars instead of a single expanded dataset manifest. A changed input or output requires a new work root. Raw/model roots must not contain the work root. A work-root lock prevents concurrent writers; inspect the recorded PID before removing a lock left by a crashed controller. Interrupted partial stage outputs remain available for inspection and are not silently reused or deleted. Training itself supports explicit `train.py --resume .../last.pt`; inspect the failed stage before using that separate recovery interface.

Stopping after training or calibration sets `completed_through` and leaves `complete=false`. With no evaluation plans, full execution refuses to claim a closed evaluation loop. A simulator error, missing native batch, absent validation checkpoint or incomplete evaluation also prevents completion. Each stage logs to `<work_root>/<stage>.log`. The pipeline includes current outputs and never imports historical paper success rates into its summaries.

## Validation boundary

The 100 passing unit/integration tests exercise actual raw-format decoding on small generated fixtures, split/cache contracts, differentiable synthetic training through best-checkpoint selection and calibration, and orchestration failure/resume behavior. Synthetic inputs and mock backbones are labeled tests; they are not simulation benchmark results. A separate RTX 5090 check loads real XR-1/DINO weights and verifies native action parity and conditioning gradients. Complete benchmark runs additionally require the datasets and installed simulator assets. Historical table values require their own matching original run records.
