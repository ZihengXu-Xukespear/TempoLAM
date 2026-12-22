# RoboDojo simulation rollouts

Use the pinned RoboDojo checkout with its XPolicyLab submodule, simulation assets, local XR-1 weights and installed simulator and policy environments. The policy environment must import this release's `tempolam`. In a copy of `configs/robodojo_deploy.example.json`, supply absolute paths for the native model directory (the directory containing `config.py`), processor, DINOv2 and the newly calibrated TempoLAM checkpoint. For the frozen native baseline set `variant` to `native` and remove the TempoLAM checkpoint and unused DINO paths. Set a free loopback port. Each output directory holds one policy run.

## Frozen episode plan

Supply a JSON list with a unique string `id`, canonical base `task`, benchmark `group`, integer `seed` and `layout_id` per row. For Generalize also provide `scene` as `standard` or `randomized`. These correspond to the official base task and its `_random` counterpart. Other groups are Precision, Long-Horizon and Open. The runner uses the plan's task and seed for each simulator invocation.

`seed` selects the upstream evaluation-layout directory. Within each task in that directory, `layout_id` is the zero-based index of the filename after sorting its numeric suffix. For example, the first file `fixture_6.json` has layout ID 0. Add `layout_sha256` to the plan to freeze the actual asset across independent runs. The runner always records each selected layout hash. One invocation processes one official task and seed. The upstream simulator begins at layout 0, walks in order, and can abandon unstable layouts. Any difference between the planned and executed set prevents completion. For cross-policy comparisons retain the same plan and layout assets. [Upstream seed selection](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/f57e1633ffed59761bc8e568cfe7530c4b33381c/env/seed_manager/seed_manager.py#L24-L49)

For a one-layout smoke run, choose a task, seed directory and layout that are present in the installed assets. The following row illustrates the format.

```json
[{"id":"hang-mugs-standard-0","task":"hang_mugs","group":"Generalize","scene":"standard","seed":42,"layout_id":0}]
```

```bash
python scripts/evaluate_robodojo.py --robodojo-root "$ROBODOJO_ROOT" \
  --policy-python "$POLICY_PYTHON" --simulator-python "$SIMULATOR_PYTHON" \
  --config "$DEPLOY_CONFIG" --plan "$PLAN" --output "$NEW_OUTPUT" --smoke
```

Omit `--smoke` for a complete cohort. Each selected task then requires 50 episodes, with 25 standard and 25 randomized layouts for Generalize. A one-task cohort covers that task only. Smoke runs emit per-episode outcomes and a diagnostic completion summary. They do not report paper-cohort metrics. The script accepts an optional `--device-id` and `--ready-timeout` in seconds.

The runner installs the release callback into the official checkout if absent. It reuses a matching callback, checks that the installed simulator registration uses a single environment, and rejects code mismatches. The policy process receives a frozen copy of the supplied deployment config. After that process listens, the wrapper launches the official Isaac simulator client for each task and seed. It stops its policy process on success, failure or interruption. Choose a new output directory for a retry. The simulator retains native raw results and videos under its own `eval_result/RoboDojo` tree. [Official policy server](https://github.com/XPolicyLab/XPolicyLab/blob/5d0be1499634d3176258c8f2e31f5fe816497b0a/setup_policy_server.py#L19-L65) · [Official client](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/f57e1633ffed59761bc8e568cfe7530c4b33381c/src/eval_client/main.py#L305-L337)

## Result evidence

To restrict a frozen plan to one specific policy, rows can include a `weights_sha256` object matching the capture's named weight hashes. A shared cross-policy plan can omit it. Each ledger still records the actual policy's hashes.

Successful verification produces `capture.json`, `episodes.jsonl` and `summary.json`. The capture records the plan, deployment and weight hashes, layout filenames and hashes, run IDs and official result hashes. The official detail rows provide binary success and Score in [0,1]. Only the top-level official Score is already on a 0–100 scale. The runner verifies both official totals, matches each detail's actual layout ID, and records per-episode Score in [0,1]. Full cohorts are aggregated by `scripts/evaluate.py --robodojo-ledger`. [Official result writer](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/f57e1633ffed59761bc8e568cfe7530c4b33381c/src/eval_client/eval_env.py#L728-L763)

To recheck a completed launch against its original official files and model assets on the same host, choose a new ledger filename.

```bash
python scripts/normalize_robodojo_results.py --robodojo-root "$ROBODOJO_ROOT" \
  --capture "$NEW_OUTPUT/capture.json" --plan "$NEW_OUTPUT/plan.json" \
  --config "$NEW_OUTPUT/deployment.json" --output "$NEW_OUTPUT/rechecked.jsonl"
```
