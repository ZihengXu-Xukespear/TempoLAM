<p align="center">
  <img src="assets/readme/banner.svg" width="100%" alt="TempoLAM — Stable Event Content and Adaptive Temporal Alignment for Long-Horizon Manipulation">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.07906"><img height="38" src="assets/readme/paper.svg" alt="Paper on arXiv"></a>
  <a href="https://zihengxu-xukespear.github.io/research/tempolam/"><img height="38" src="assets/readme/project.svg" alt="Project page"></a>
  <a href="#quick-start"><img height="38" src="assets/readme/start.svg" alt="Quick start"></a>
  <a href="#citation"><img height="38" src="assets/readme/citation.svg" alt="Cite TempoLAM"></a>
</p>

Placing a cup in a dishwasher can take several action chunks. The goal stays the same even as the arm slows down near the rack. **TempoLAM** remembers that goal and adapts the next chunk to how the robot responded to recent commands.

<p align="center">
  <a href="https://zihengxu-xukespear.github.io/assets/tempolam/robodojo-classify-objects.mp4"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/robodojo.png">
    <img width="30%" src="assets/readme/robodojo.webp" alt="RoboDojo — two arms sort objects into three trays. Play the full video.">
  </picture></a>
  <a href="https://zihengxu-xukespear.github.io/assets/tempolam/robocasa-load-dishwasher-wrist-center.mp4"><picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/robocasa.png">
    <img width="67.5%" src="assets/readme/robocasa.webp" alt="RoboCasa365 — a robot loads a cup and bowl into the dishwasher and closes the door. Play the full video.">
  </picture></a>
  <br>
  <sub>3× previews · Full videos &nbsp; <a href="https://zihengxu-xukespear.github.io/assets/tempolam/robodojo-classify-objects.mp4">▶ RoboDojo</a> &nbsp; / &nbsp; <a href="https://zihengxu-xukespear.github.io/assets/tempolam/robocasa-load-dishwasher-wrist-center.mp4">▶ RoboCasa365</a></sub>
</p>

On the left, two arms sort objects into three trays. On the right, the wrist camera sits between two external views as the robot loads a cup and a bowl, then closes the dishwasher.

<p align="center">
  <a href="#how-it-works">Method</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#training-and-calibration">Training</a> &nbsp;·&nbsp;
  <a href="#evaluation">Evaluation</a> &nbsp;·&nbsp;
  <a href="docs/code_overview_zh.md">中文</a>
</p>

## How it works

The timeline shows a robot picking up a sponge, scrubbing a cutting board and releasing the sponge. Several replans belong to the same event. During scrubbing, the robot can keep the same intent while adjusting each stroke to the motion it observes.

[![TempoLAM architecture. The Event Content Encoder holds an event code across replans. The Adaptive Temporal Mapper uses that code and recent motion to condition the next action chunk.](assets/readme/architecture.webp)](https://zihengxu-xukespear.github.io/assets/tempolam/architecture.pdf)

1. **Keep the current goal.** The [Event Content Encoder (ECE)](src/tempolam/models.py) reads the instruction, recent observations and past events. It holds one event code until it detects a boundary, then stores the completed event in memory.
2. **Adapt to the motion.** The [Adaptive Temporal Mapper (ATM)](src/tempolam/runtime.py) uses that same code to interpret recent commands and visual changes over time. Its motion history resets when the event changes.
3. **Generate the next chunk.** In simulation, [Xiaomi-Robotics-1 (XR-1)](src/tempolam/xr1.py) stays frozen. The event code conditions its state tokens, and the tempo context conditions its action tokens through residual connections.

[Architecture PDF](https://zihengxu-xukespear.github.io/assets/tempolam/architecture.pdf) · [Paper-to-code map](docs/paper_map.md)

## Results

Task success rates reported in the [paper](https://arxiv.org/abs/2612.07906). The Piper comparison uses a fine-tuned XR-1 baseline and 60 trials per method across three tasks.

| Evaluation | XR-1 | TempoLAM | Gain |
|:--|--:|--:|--:|
| [RoboCasa365 · Overall](https://arxiv.org/html/2612.07906v1#S4.T1) | 57.4% | **62.3%** | +4.9 pp |
| [RoboDojo · Long-Horizon](https://arxiv.org/html/2612.07906v1#S4.T2) | 23.67% | **26.75%** | +3.08 pp |
| [AgileX Piper · Overall](https://arxiv.org/html/2612.07906v1#S4.T3) | 38.3% | **55.0%** | +16.7 pp |

### RoboCasa365 rollouts

In these two examples, XR-1 repeatedly attempts to grasp the sponge or bowl. TempoLAM completes the grasp and goes on to scrub the board or stack the bowls in the cabinet. Each pair shows XR-1 above TempoLAM.

[![Paired XR-1 and TempoLAM rollouts on Scrub Cutting Board and Stack Bowls in Cabinet. Open the original PDF for timestamps and close-ups.](assets/readme/robocasa-rollouts.webp)](https://zihengxu-xukespear.github.io/assets/tempolam/robocasa-rollouts.pdf)

### Real robot

Each row follows one AgileX Piper rollout from left to right. Select a row to see all twelve frames per task.

**01 · Ordered tray stacking** — Arrange three blocks in the tray, then stack the red bar on the green one.

[![Piper arranges the blocks in a blue tray and completes the stack.](assets/readme/piper-ordered-tray.webp)](https://zihengxu-xukespear.github.io/assets/tempolam/piper-rollouts.webp)

**02 · Plate clearing and replacement** — Remove two objects in order, then place the red bar on the plate.

[![Piper clears the plate and places the replacement.](assets/readme/piper-plate-clearing.webp)](https://zihengxu-xukespear.github.io/assets/tempolam/piper-rollouts.webp)

**03 · Two-pair block stacking** — Stack yellow on red, then blue on green.

[![Piper completes two stacks of colored blocks.](assets/readme/piper-block-stacking.webp)](https://zihengxu-xukespear.github.io/assets/tempolam/piper-rollouts.webp)

[Full sequences](https://zihengxu-xukespear.github.io/assets/tempolam/piper-rollouts.webp) · [Original figure (PDF)](https://zihengxu-xukespear.github.io/assets/tempolam/piper-rollouts.pdf)

## Quick start

This repository provides the **RoboCasa365 and RoboDojo simulation workflows** from data preparation through training, evaluation, ablations and analysis. Supply datasets and model checkpoints separately.

### Installation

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

### Dependencies and data

- [Xiaomi-Robotics-1](https://huggingface.co/XiaomiRobotics): native model and matching processor.
- [DINOv2](https://github.com/facebookresearch/dinov2): ViT-B/14 visual features.
- [UVD](https://github.com/zcczhang/UVD): numerical event decomposition; its component is included with license and attribution.
- RoboCasa365 or RoboDojo: official datasets, environments, and simulation assets.

Use `scripts/fetch_dependencies.py` and `scripts/download_models.py` for external dependencies and models. Follow the [RoboCasa data guide](docs/robocasa_data.md) or [RoboDojo data guide](docs/robodojo_data.md) for download and conversion. Store generated assets outside this source directory.

### Complete simulation workflow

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

## Repository guide

| Directory | Contents |
|:--|:--|
| [`src/tempolam/`](src/tempolam/) | ECE, ATM, event memory, XR-1 conditioning, training and metrics |
| [`scripts/`](scripts/) | Data preparation, training, calibration, evaluation and plotting |
| [`configs/`](configs/) | Benchmark templates, native baselines and component ablations |
| [`integrations/robodojo/`](integrations/robodojo/) | XR-1 plugin and official RoboDojo evaluator interface |
| [`environment/`](environment/) | Dependency profiles, pinned revisions and the recorded RTX 5090 environment |
| [`tests/`](tests/) | Unit and integration tests |
| [`docs/`](docs/) | Installation, schemas, benchmark workflows and method mapping |

### Analysis

- `scripts/export_event_embeddings.py`: export representations at annotated causal event entries.
- `scripts/evaluate_retrieval.py`: cosine Recall@1 globally and within tasks, averaged equally across trajectories.
- `scripts/plot_tsne.py`: fit all TEST events, then display selected classes.
- `scripts/count_parameters.py`: count training and inference parameters.
- `scripts/profile_inference.py`: measure preprocessing and policy latency, P50/P95, and peak reserved GPU memory.

See the [Chinese code overview](docs/code_overview_zh.md), [method-to-code map](docs/paper_map.md) and [implementation and validation details](docs/reproduction_status.md). Third-party licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Validation

The [recorded CUDA checks](VALIDATION.json) cover installation, 100 unit and integration tests, and XR-1 and DINOv2 execution with real weights on synthetic inputs. The training and calibration commands produced a validation-selected checkpoint on a synthetic fixture. See [experiment inputs](docs/paper_alignment.md) for the assets needed to reproduce the paper results.

## Citation

```bibtex
@misc{xu2026tempolamstableeventcontent,
  title         = {{TempoLAM}: Stable Event Content and Adaptive Temporal Alignment for Long-Horizon Manipulation},
  author        = {Ziheng Xu and Huaidong Zhang},
  year          = {2026},
  eprint        = {2612.07906},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.07906}
}
```

## License

TempoLAM code is released under the [MIT License](LICENSE), copyright TempoLAM contributors. The included UVD numerical subset retains its original MIT/BSD notices. Models, datasets and other dependencies have their own licenses; see [third-party notices](THIRD_PARTY_NOTICES.md).
