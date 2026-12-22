# Installation and pinned external assets

Run these commands from the repository root on Linux. Keep environments, third-party checkouts, datasets and weights outside this directory. `environment/upstreams.json` pins public source revisions and identifies external weights; it is a release dependency manifest, not a record of every historical experiment environment.

## 1. Choose an environment

The policy installer requires **Python 3.12**. Profiles are pinned in `environment/requirements-*.txt`:

| Profile | Purpose |
|---|---|
| `core` | PyTorch/NumPy model and runtime logic |
| `xr1` | Hugging Face XR-1 model/processor, feature and dataset preparation |
| `analysis` | Retrieval visualization and numerical analysis |
| `uvd` | Decomposition-only numerical dependencies |
| `data` | Public download clients, Parquet/HDF5 readers and video/image decoding |
| `robodojo-policy` | Native XPolicyLab XR-1 policy dependencies, in a separate environment |

The first five profiles can be combined. Select `robodojo-policy` separately, optionally adding `data`: its native checkpoint loader follows upstream dependency versions, which differ from the Hugging Face profile. RoboDojo's **simulator** uses a separate Python 3.11 environment (Section 4).

For GPU training and inference on the RTX 5090:

```bash
python3.12 scripts/install_environment.py --venv ../tempolam-rtx5090-env \
  --profile xr1 analysis uvd data --torch-build cu128
../tempolam-rtx5090-env/bin/python scripts/check_environment.py \
  --profile xr1 analysis uvd data --output ../tempolam-environment.json
../tempolam-rtx5090-env/bin/python scripts/check_gpu.py --output ../tempolam-gpu-witness.json
../tempolam-rtx5090-env/bin/python -m unittest discover -s tests -v
```

For the Hugging Face XR-1, feature preparation and analysis toolchain:

```bash
python3.12 scripts/install_environment.py --venv ../tempolam-xr1-env \
  --profile xr1 analysis uvd --torch-build cu128 --dry-run
python3.12 scripts/install_environment.py --venv ../tempolam-xr1-env \
  --profile xr1 analysis uvd --torch-build cu128
../tempolam-xr1-env/bin/python scripts/check_environment.py \
  --profile xr1 analysis uvd --output ../tempolam-xr1-environment.json
```

`--index-url` selects the package index for non-PyTorch dependencies; for example, `--index-url https://pypi.tuna.tsinghua.edu.cn/simple`. CUDA wheels always use the official PyTorch index. `--dry-run` prints commands without creating the environment. The installer refuses existing environment directories; choose a new path for a clean installation. It installs a source snapshot, so rerun installation in a new environment after changing source. The `cu128` build requires a compatible NVIDIA driver for GPU execution. Run `scripts/check_gpu.py` to perform a seeded TempoLAMCore CUDA forward/backward witness; it exits with an error if CUDA is unavailable. Tests and model execution use the chosen environment's Python executable, not the system Python.

The complete package versions verified on RTX 5090 are saved in `environment/requirements-rtx5090-lock.txt`, with the hardware/environment description in `environment/server/rtx5090.json`. To reproduce that package snapshot in a new Python 3.12 environment:

```bash
python3.12 -m venv ../tempolam-locked-env
../tempolam-locked-env/bin/python -m pip install -r environment/requirements-rtx5090-lock.txt
../tempolam-locked-env/bin/python -m pip install --no-deps --no-build-isolation .
../tempolam-locked-env/bin/python -m pip check
../tempolam-locked-env/bin/python scripts/check_gpu.py
```

One optional native-decoder parity test uses the pinned XPolicyLab source. Set `TEMPOLAM_XPOLICYLAB_ROOT` to that checkout when running the test suite; it is skipped when the checkout is absent.

## 2. Fetch exact public source revisions

```bash
python3.12 scripts/fetch_dependencies.py --destination ../tempolam-deps \
  --names xr1 dinov2 robocasa --dry-run
python3.12 scripts/fetch_dependencies.py --destination ../tempolam-deps \
  --names xr1 dinov2 robocasa
```

The fetcher checks out detached revisions from `upstreams.json`; it downloads source only, not weights or datasets. An existing checkout with a different revision is rejected. Fetching a source tree does not install its simulator or assets. Follow the [RoboCasa installation guide](https://robocasa.ai/docs/introduction/installation.html) for system dependencies and simulation assets, then verify the pinned source revision before evaluation.

Optionally create a JSON map of repository names to the checkout paths, for example `{"xr1":"../tempolam-deps/xr1","dinov2":"../tempolam-deps/dinov2"}`, and pass it to:

```bash
../tempolam-xr1-env/bin/python scripts/check_environment.py \
  --profile xr1 analysis uvd --source-paths source_paths.json \
  --output ../tempolam-environment-and-source-check.json
```

The checker verifies requested package versions and the supplied source revisions/tracked-file cleanliness. It does not load weights or initialize a simulator.

## 3. Supply weights and data through explicit paths

The Hugging Face RoboCasa adapter expects the **matching model and processor** from `XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365`, revision `3a6d0293bfa90759d34a7fc48c2c62413cd7bcf4`. This identity is recovered from download metadata; live availability was not validated during packaging. Use the same snapshot for both. The native RoboDojo checkpoint family is different and uses its own `config.py` and native checkpoint file; see Section 4.

DINOv2 uses the pinned source and the ViT-B/14 pretrained weights identified in `upstreams.json`. Set `xr1_checkpoint`, `dinov2_source`, `dinov2_weights` and the trained `tempolam_checkpoint` in the inference configuration. Record the actual weight-file hashes with your run. Data and benchmark assets remain external; [data_format.md](data_format.md) defines the trajectory contract. No installer downloads author-trained TempoLAM weights or demonstrations.

UVD preprocessing uses the attributed numerical subset in `src/tempolam/_vendor/uvd`, preserving the upstream decomposition and kernel-regression implementation. Its source revision and licenses are retained with the files. The `uvd` profile supplies SciPy/scikit-learn; **do not install the old complete UVD package into the policy environment**. Its upstream Python 3.9 and legacy Torch/RL requirements differ from this release. The full UVD checkout is optional for source inspection or parity checks, using `fetch_dependencies.py --names uvd`.

## 4. RoboDojo: separate simulator and native policy processes

Fetch the pinned simulator and its pinned submodules:

```bash
python3.12 scripts/fetch_dependencies.py --destination ../tempolam-deps \
  --names robodojo
```

This uses `git submodule update --init --recursive` and checks the recorded gitlink SHAs. Do not substitute `git submodule update --remote`, which advances dependencies. The selected RoboDojo tree pins XPolicyLab, IsaacLab and cuRobo; the latter two use the fork URLs recorded in `.gitmodules`.

Install the simulation environment according to the [official RoboDojo installation guide](https://robodojo-benchmark.com/doc/usage/install-and-download/) and the [pinned installer](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/f57e1633ffed59761bc8e568cfe7530c4b33381c/scripts/install.sh). That revision uses **Python 3.11, Isaac Sim 5.1.0, Torch 2.7.0/cu128, torchvision 0.22.0 and NumPy 1.26.0**. Its full installer includes a remote-submodule update step: preserve the pinned checkouts above instead of running that step. System dependencies, simulator licensing and simulation assets follow upstream installation instructions. Do not install the Python 3.12 policy profile over the simulator environment.

Create the separate native policy environment:

```bash
python3.12 scripts/install_environment.py --venv ../tempolam-dojo-policy-env \
  --profile robodojo-policy --torch-build cu128 --dry-run
python3.12 scripts/install_environment.py --venv ../tempolam-dojo-policy-env \
  --profile robodojo-policy --torch-build cu128
../tempolam-dojo-policy-env/bin/python scripts/check_environment.py \
  --profile robodojo-policy --output ../tempolam-dojo-policy-environment.json
```

The native policy uses the checkpoint format and model loader documented in the pinned [XR-1 post-training guide](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1/blob/0dd7aef8dc87296246aae812a1f59ccb708e5546/xr1/README.md) and XPolicyLab's `policy/Xiaomi_Robotics_1/README.md`. Keep the native checkpoint normalization configuration together with its weights. The official constructor requires FlashAttention 2: this installer builds `flash-attn==2.8.3` without isolation after installing PyTorch and Ninja, so a Linux CUDA toolkit/build environment is required. XPolicyLab's asynchronous websocket API uses the pinned 15.0.1 transport and msgpack-numpy. Both the simulator and policy processes must be able to import their intended XPolicyLab checkout; select the appropriate Python/environment when starting each process. Follow [simulation_pipeline.md](simulation_pipeline.md) for public model/data downloads and the small Qwen configuration cache required by the native Hub-ID lookup, and [robodojo_evaluation.md](robodojo_evaluation.md) for complete result capture.

## 5. Validation scope

Package/version and source-revision checks are installation diagnostics. The test suite is recorded in `VALIDATION.json`. The core GPU witness checks CUDA model execution and gradients; the separate real-checkpoint check in Section 6 loads the pretrained weights. Neither runs Isaac simulation. After installing external assets, validate those paths in the target environment before comparing experimental results.

## 6. Real-checkpoint CUDA check

After setting the asset paths, run:

```bash
../tempolam-rtx5090-env/bin/python scripts/check_native_gpu.py \
  --checkpoint "$XR1_CHECKPOINT" \
  --dinov2-source "$DINO_SOURCE" --dinov2-weights "$DINO_WEIGHTS" \
  --output ../tempolam-native-gpu.json
```

This loads the real XR-1 and DINO weights, uses seeded synthetic camera/state inputs, checks five-step native action decoding and zero-residual parity, and performs two updates of the added conditioning modules through the frozen action decoder. The JSON records shapes, differences, finite losses, and GPU memory. It is an interface and gradient check, not a simulator task-success evaluation.
