# TempoLAM

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Code for **TempoLAM: Stable Event Content and Adaptive Temporal Alignment for Long-Horizon Manipulation**.

This repository contains our TempoLAM code for RoboCasa365 and RoboDojo: data preparation, training, evaluation, ablations, and analysis. Datasets, pretrained models, and experiment checkpoints are stored separately.

## Repository contents

| Directory | Contents |
|---|---|
| `src/tempolam/` | Causal ECE, ATM, event memory, residual XR-1 conditioning, joint training, data and metric utilities. |
| `scripts/` | Dependency/model/data download, conversion, feature preparation, training, calibration, evaluation and plotting entrypoints. |
| `configs/` | RoboCasa365/RoboDojo templates, native baselines, ECE-only and ATM-only ablations, and complete pipeline examples. |
| `integrations/robodojo/` | XR-1 policy plugin and the official RoboDojo evaluator interface. |
| `environment/` | Dependency profiles, pinned upstream revisions and the recorded RTX 5090 environment. |
| `tests/` | Unit and integration tests for model behavior, replay, input alignment, data conversion and evaluation. |
| `docs/` | Installation, data schemas, benchmark workflows, method mapping and a Chinese code overview. |

The repository contains source and configuration templates. Datasets, pretrained weights, training checkpoints, videos and generated experiment outputs are external inputs or outputs.

## Validation status

On an A800, the package built and installed with the pinned dependencies, and 100 unit and integration tests passed. Real XR-1 and DINOv2 weights passed the interface check on synthetic inputs. The public training and calibration commands produced a validation-selected checkpoint from a synthetic fixture. These checks cover installation, model execution and the training interface. See [validation details](VALIDATION.json) and [experiment inputs](docs/paper_alignment.md) for full benchmark runs.

## Installation

Follow [installation.md](docs/installation.md) for the pinned Python 3.12 dependencies and upstream revisions. Run commands from this directory on Linux:

```bash
export TEMPOLAM_ENV="${TEMPOLAM_ENV:-$PWD/../tempolam-rtx5090-env}"
python3.12 scripts/install_environment.py --venv "$TEMPOLAM_ENV" --profile xr1 analysis uvd data --torch-build cu128
"$TEMPOLAM_ENV/bin/python" scripts/check_environment.py --profile xr1 analysis uvd data
"$TEMPOLAM_ENV/bin/python" scripts/check_gpu.py
"$TEMPOLAM_ENV/bin/python" -m unittest discover -s tests -v
source "$TEMPOLAM_ENV/bin/activate"
```

Use the `xr1` profile and CUDA 12.8 for XR-1 training and inference. RoboDojo uses a separate policy profile and simulator environment. The `data` and `uvd` profiles provide dataset conversion and event decomposition dependencies.

## Dependencies and data

- [Xiaomi-Robotics-1](https://huggingface.co/XiaomiRobotics): native model and matching processor.
- [DINOv2](https://github.com/facebookresearch/dinov2): ViT-B/14 visual features.
- [UVD](https://github.com/zcczhang/UVD): numerical event decomposition; its component is included with license and attribution.
- RoboCasa365 or RoboDojo: official datasets, environments, and simulation assets.

Use `scripts/fetch_dependencies.py` and `scripts/download_models.py` for external dependencies and models. Follow the [RoboCasa data guide](docs/robocasa_data.md) or [RoboDojo data guide](docs/robodojo_data.md) for download and conversion. Store generated assets outside this source directory.

## Complete simulation workflow

The [simulation workflow](docs/simulation_pipeline.md) connects data conversion, visual/language features, trajectory splits, native input caches, training, boundary calibration, and evaluation.

Copy the appropriate `configs/pipeline_*.example.json` to your working directory and set the asset paths, training budget, UVD settings, and evaluation plans. Inspect the plan before execution:

```bash
python scripts/run_pipeline.py --config pipeline.json
python scripts/run_pipeline.py --config pipeline.json --execute
```

The examples are configuration templates. The [data format](docs/data_format.md) specifies the trajectory schema. RoboCasa uses complete 20 Hz control rows and `--observation-stride 2` for nominal 0.1-second observations. RoboDojo uses a 25 Hz control stream. Normalization statistics are computed from the training split.

## Training and calibration

```bash
python scripts/train.py --config configs/robocasa_full.json --manifest splits/train_manifest.json --data-root "$DATA_ROOT" --statistics splits/statistics.json --xr1-checkpoint "$XR1_CHECKPOINT" --output runs/full
python scripts/calibrate_boundary.py --checkpoint runs/full/best.pt --manifest splits/train_manifest.json --data-root "$DATA_ROOT" --output runs/full/calibrated.pt
```

Training selects the checkpoint with the lowest validation action loss. Resume with `--resume runs/full/last.pt`. Checkpoints preserve the model, optimizer, random-number-generator state, replay assignments, and model-selection state.

Use `configs/robocasa_ece_only.json` and `configs/robocasa_atm_only.json` for component ablations. Use `--encoder pool` or `--encoder gru` with the full variant for representation baselines. Keep demonstrations and training budgets matched across comparisons. See [RoboDojo integration](docs/robodojo.md) for its loader and training setup.

## Evaluation

Set model and asset paths using `configs/inference_robocasa.example.json`. Share the same saved evaluation plan across compared methods, and use separate output directories:

```bash
python scripts/build_eval_plan.py --tasks tasks.json --protocol robocasa-main --episodes 50 --output eval_main.json
python scripts/evaluate.py --config inference.json --plan eval_main.json --output results/main
python scripts/build_eval_plan.py --tasks cs16_tasks.json --protocol robocasa-tempo --episodes 25 --intervention speed --multiplier .75 --output eval_speed075.json
python scripts/evaluate.py --config inference.json --plan eval_speed075.json --output results/speed075
```

Observation-interval interventions use `--intervention observation` with multiplier `2` or `0.5`; execution-speed interventions use `0.75` or `1.25`. Schedules start at nominal tempo and are independent of event boundaries. Hold lengths are configured with `--min-hold` and `--max-hold` in action chunks. Task failures and execution errors are recorded separately.

RoboDojo uses the [official evaluation integration](docs/robodojo_evaluation.md), including Score and success-rate aggregation. See [evaluation protocols](docs/paper_alignment.md) for cohort and metric definitions.

## Analysis and documentation

- `scripts/export_event_embeddings.py`: export representations at annotated causal event entries.
- `scripts/evaluate_retrieval.py`: cosine Recall@1 globally and within tasks, averaged equally across trajectories.
- `scripts/plot_tsne.py`: fit all TEST events, then display selected classes.
- `scripts/count_parameters.py`: count training and inference parameters.
- `scripts/profile_inference.py`: measure preprocessing and policy latency, P50/P95, and peak reserved GPU memory.

See the [Chinese code overview](docs/code_overview_zh.md), [method-to-code map](docs/paper_map.md) and [implementation and validation details](docs/reproduction_status.md). Third-party licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

TempoLAM code is released under the [MIT License](LICENSE), copyright TempoLAM contributors. The included UVD numerical subset retains its original MIT/BSD notices. Models, datasets and other dependencies have their own licenses; see [third-party notices](THIRD_PARTY_NOTICES.md).
