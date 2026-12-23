import argparse
import json
from pathlib import Path
import numpy as np
import torch

from tempolam.data import load_symbol
from tempolam.metrics import aggregate, aggregate_robodojo, validate_plan
from tempolam.policy import OnlinePolicy
from tempolam.tempo import UnrepresentablePath, retime_actions


def rollout(policy, env, entry, config):
    observation, _ = env.reset(entry["seed"])
    policy.reset()
    policy_seed = entry.get("policy_seed", entry["seed"])
    torch.manual_seed(policy_seed)
    policy.observe(observation, 0.)
    steps = chunk = 0
    success = done = False
    info = {}
    last_observed = 0.
    intervention = entry.get("intervention", "none")
    schedule = entry.get("schedule")
    interval = float(config.get("observation_interval", .1))
    if interval <= 0:
        raise ValueError("Observation interval must be positive")
    speed_protocol = config.get("speed_protocol", "aligned_v2")
    if intervention == "speed" and speed_protocol not in ("aligned_v2", "uniform_v1"):
        raise ValueError("Unknown speed_protocol. Use aligned_v2 or uniform_v1.")
    aligned = intervention == "speed" and speed_protocol == "aligned_v2"
    replan_observations = approximated_chunks = 0
    retimer = load_symbol(config["retimer"]) if intervention == "speed" and config.get("retimer") else None
    while steps < env.horizon and not done and not success:
        # Odd-length chunks can end between regular observations. Give XR-1,
        # ECE and ATM the same latest frame without shifting the sampling clock.
        if aligned and steps / env.control_hz > last_observed + 1e-9:
            policy.observe(observation, steps / env.control_hz)
            replan_observations += 1
        actions = np.asarray(policy.act())
        if actions.ndim != 2 or not len(actions):
            raise ValueError("Expected a nonempty native action chunk")
        width = getattr(env, "command_width", actions.shape[1])
        if actions.shape[1] < width:
            raise ValueError("Policy chunk is shorter than the native command width")
        actions = actions[:, :width]
        scale = float(schedule[chunk]) if schedule is not None else 1.
        if intervention == "speed" and scale != 1.:
            # Sample the command reference on the control grid. Achieved robot
            # poses depend on the native controller and are not measured here.
            motion = [j for j in config["motion_indices"] if j < width]
            discrete = [j for j in config["discrete_indices"] if j < width]
            expected_ticks = max(1, int(np.floor(len(actions)/scale+.5)))
            details = {}
            options = {} if retimer else dict(preserve_turns=aligned, diagnostics=details)
            actions = np.asarray((retimer or retime_actions)(
                actions, scale, motion, discrete, config.get("incremental_actions", True), **options))
            approximated_chunks += int(details.get("approximated", False))
            if actions.shape != (expected_ticks, width) or not np.isfinite(actions).all():
                raise ValueError("Retimer returned invalid commands or a duration inconsistent with the control grid")
        sample_interval = interval * (scale if intervention == "observation" else 1.)
        for action in actions:
            start = steps / env.control_hz
            observation, done, info = env.step(action)
            steps += 1
            end = steps / env.control_hz
            policy.record_executed(getattr(env, "last_issued_command", action), start, end)
            success = bool(info["success"])
            if end-last_observed >= sample_interval-1e-9:
                policy.observe(observation, end)
                last_observed = end
            if success or done or steps >= env.horizon:
                break
        chunk += 1
    result = dict(success=success, steps=steps, error=None)
    if intervention == "speed":
        result.update(speed_protocol=speed_protocol, replan_observations=replan_observations)
        if aligned and not retimer:
            result["approximated_chunks"] = approximated_chunks
    if "score" in info:
        result["score"] = float(info["score"])
    return result


def rollout_summary(rows, plan, protocol, config):
    if len(rows)!=len(plan) or {row["id"] for row in rows}!={entry["id"] for entry in plan}:
        raise ValueError("Expected exactly one outcome for each planned episode")
    summary = aggregate(rows)
    summary["protocol"] = protocol
    if any(e.get("intervention") == "speed" for e in plan):
        summary["speed_protocol"] = config.get("speed_protocol", "aligned_v2")
        summary["replan_observations"] = sum(row.get("replan_observations", 0) for row in rows)
        if summary["speed_protocol"] == "aligned_v2" and not config.get("retimer"):
            summary["approximated_chunks"] = sum(row.get("approximated_chunks", 0) for row in rows)
        summary["retiming_scope"] = config.get("retimer") or "command_coordinates_only"
        summary["physical_path_verification"] = "not measured by this evaluation"
    return summary


def main():
    parser = argparse.ArgumentParser()
    for field in ("plan", "output"):
        parser.add_argument("--"+field, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", help="RoboCasa policy configuration")
    mode.add_argument("--robodojo-ledger", help="JSONL normalized from official RoboDojo episode receipts; requires the frozen evaluation plan")
    parser.add_argument("--environment-factory", default="tempolam.benchmarks:robocasa_factory")
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    if args.robodojo_ledger:
        rows = [json.loads(line) for line in Path(args.robodojo_ledger).read_text().splitlines() if line.strip()]
        summary = aggregate_robodojo(rows, plan)
        folder = Path(args.output)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder/"summary.json").open("x") as stream:
            json.dump(summary, stream, indent=2)
        return
    config = json.loads(Path(args.config).read_text())
    protocol = validate_plan(plan)
    policy = OnlinePolicy(config)
    factory = load_symbol(args.environment_factory)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    ledger = output/"episodes.jsonl"
    rows = []
    with ledger.open("x") as stream:
        for entry in plan:
            env = None
            row = {k:entry[k] for k in ("id","task","group","seed")}
            row["policy_seed"] = entry.get("policy_seed", entry["seed"])
            try:
                env = factory(entry)
                row.update(rollout(policy, env, entry, config))
            except UnrepresentablePath as error:
                row.update(success=None, protocol_ineligible=True, error=str(error))
            except Exception as error:
                row.update(success=None, error=type(error).__name__+": "+str(error))
            finally:
                if env is not None:
                    env.close()
            rows.append(row)
            stream.write(json.dumps(row)+"\n")
            stream.flush()
    summary = rollout_summary(rows, plan, protocol, config)
    (output/"summary.json").write_text(json.dumps(summary, indent=2))
    if not summary["complete"]:
        raise SystemExit("Incomplete evaluation; see episodes.jsonl")


if __name__ == "__main__":
    main()
