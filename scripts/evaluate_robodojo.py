"""Run the official single-environment RoboDojo evaluator on a frozen plan."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from uuid import uuid4

from normalize_robodojo_results import (check_planned_weights, component, detail_rows, layout_identity, normalize,
                                       official_result, plan_groups, read_json, sha, weight_identity)


SCRIPTS = Path(__file__).resolve().parent


def save_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def ensure_plugin(repo, config):
    plugin = repo / "XPolicyLab/policy/TempoLAM"
    if not plugin.exists():
        subprocess.run([sys.executable, str(SCRIPTS / "run_robodojo.py"), "--stage", "install-plugin",
                        "--robodojo-root", str(repo), "--config", str(config)], check=True)
    deployed = read_json(plugin / "deploy.yml")
    if deployed.get("policy_name") != "TempoLAM" or deployed.get("bench_name") != "RoboDojo" or deployed.get("eval_batch") is not False:
        raise ValueError(f"Existing plugin has an incompatible simulator registration at {plugin}")
    for source in (SCRIPTS.parent / "integrations/robodojo").glob("*.py"):
        if sha(source) != sha(plugin / source.name):
            raise ValueError(f"Plugin differs from the release at {plugin / source.name}. Use a separate checkout.")


def start(command, repo, env, log):
    return subprocess.Popen(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=os.name == "posix")


def stop(process):
    if process.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGTERM)
    else:
        # The Windows venv launcher starts the real interpreter as a child.
        # Signal the tree rooted at this live Popen handle, not a process name.
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


def wait_ready(server, host, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Policy server exited before readiness ({server.returncode}). See policy.log.")
        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            time.sleep(.25)
    raise TimeoutError(f"Policy server did not listen on {host}:{port} within {timeout} seconds")


def run_client(command, server, repo, env, log):
    client = start(command, repo, env, log)
    try:
        while client.poll() is None:
            if server.poll() is not None:
                raise RuntimeError(f"Policy server exited during a rollout ({server.returncode})")
            try:
                client.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        if client.returncode:
            raise subprocess.CalledProcessError(client.returncode, command)
        if server.poll() is not None:
            raise RuntimeError(f"Policy server exited before the evaluator finished ({server.returncode})")
    finally:
        stop(client)


def evaluate(args):
    repo, config, plan, out = (Path(p).resolve() for p in (args.robodojo_root, args.config, args.plan, args.output))
    cfg = read_json(config)
    plan_rows = read_json(plan)
    groups = plan_groups(plan_rows, args.smoke)
    host, port = cfg["host"], cfg["port"]
    if (cfg.get("bench_name") != "RoboDojo" or cfg.get("policy_name") != "TempoLAM"
            or cfg.get("eval_batch") is not False or cfg.get("protocol") != "ws"):
        raise ValueError("Expected the RoboDojo single-environment TempoLAM websocket configuration")
    if host not in {"localhost", "127.0.0.1"} or type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Use a local policy server and valid port in the deployment configuration")
    with socket.socket() as probe:
        probe.bind((host, port))  # Fail before launch if another server already owns the endpoint.
    xpl = repo / "XPolicyLab"
    env_type = component(cfg["env_cfg_type"])
    tag = component(cfg.get("additional_info", "supplementary"))
    yaml_read = "import sys,yaml; print(yaml.safe_load(open(sys.argv[1], encoding='utf-8'))['config_name'])"
    env_name = component(subprocess.check_output([args.simulator_python, "-c", yaml_read,
                         str(repo / "env_cfg" / (env_type + ".yml"))], text=True).strip())
    run_records = []
    for (task, seed), planned in groups.items():
        run_id = uuid4().hex
        path = official_result(repo, task, env_name, seed, tag, run_id)
        if path.parent.exists() or (path.parent.parent / f"_resume_{run_id}.json").exists():
            raise FileExistsError(f"Official run ID already exists at {path.parent}")
        layouts = layout_identity(repo, task, env_name, seed, planned)
        run_records.append(dict(official_task=task, seed=seed, run_id=run_id, layouts=layouts))
    weights = weight_identity(cfg)
    check_planned_weights(plan_rows, weights)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a new output directory. Existing files at {out} are preserved.")
    out.mkdir(parents=True, exist_ok=True)
    frozen_config, frozen_plan = out / "deployment.json", out / "plan.json"
    for source, target in ((config, frozen_config), (plan, frozen_plan)):
        with target.open("xb") as stream:
            stream.write(source.read_bytes())
    if cfg != read_json(frozen_config) or groups != plan_groups(read_json(frozen_plan), args.smoke):
        raise ValueError("Input files changed during preflight")
    capture = dict(smoke=args.smoke, plan_sha256=sha(frozen_plan), config_sha256=sha(frozen_config),
                   weights_sha256=weights, env_config_name=env_name, additional_info=tag, runs=run_records)
    save_json(out / "launch.json", capture)
    ensure_plugin(repo, frozen_config)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(repo), str(xpl), str(xpl / "policy/Xiaomi_Robotics_1/xiaomi_robotics_1/xr1"),
                                         env.get("PYTHONPATH", "")])
    if args.device_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.device_id)
    env.pop("ROBODOJO_FATAL_RESTART_COUNT", None)
    cmd = [args.policy_python, str(xpl / "setup_policy_server.py"), "--config_path", str(frozen_config)]
    with (out / "policy.log").open("x") as server_log:
        server = start(cmd, repo, env, server_log)
        try:
            wait_ready(server, host, port, args.ready_timeout)
            for run in run_records:
                task, seed, run_id = run["official_task"], run["seed"], run["run_id"]
                planned = groups[task, seed]
                client_env = dict(env, ROBODOJO_RUN_ID=run_id, EVAL_NUM=str(len(planned)))
                cmd = [args.simulator_python, str(repo / "src/eval_client/main.py"), "--task_name", task,
                       "--env_cfg_type", env_type, "--num_envs", "1", "--enable_cameras", "--device_id", "0",
                       "--policy_name", "TempoLAM", "--port", str(port), "--protocol", "ws", "--policy_server_url",
                       f"ws://{host}:{port}", "--seed", str(seed), "--host", host, "--headless", "--additional_info", tag]
                with (out / f"client-{run_id}.log").open("x") as client_log:
                    run_client(cmd, server, repo, client_env, client_log)
                path = official_result(repo, task, env_name, seed, tag, run_id)
                detail_rows(read_json(path), planned)
                run.update(exit_code=0, official_result_sha256=sha(path))
                save_json(out / f"receipt-{run_id}.json", run)
        finally:
            stop(server)
    # Re-hash the actual files after the last client. A changed checkpoint or layout
    # invalidates every dependent result, even if each upstream process exited cleanly.
    ledger = out / "episodes.jsonl"
    normalize(frozen_plan, frozen_config, capture, repo, ledger)
    save_json(out / "capture.json", capture)
    if args.smoke:
        save_json(out / "summary.json", dict(complete=True, protocol="smoke", paper_cohort=False,
                                             episodes=sum(map(len, groups.values())), seeds_verified=True))
    else:
        subprocess.run([sys.executable, str(SCRIPTS / "evaluate.py"), "--robodojo-ledger", str(ledger),
                        "--plan", str(frozen_plan), "--output", str(out)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("robodojo-root", "config", "plan", "output", "policy-python", "simulator-python"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--smoke", action="store_true", help="Explicit small diagnostic, without paper cohort metrics")
    parser.add_argument("--ready-timeout", type=float, default=600)
    parser.add_argument("--device-id", type=int, help="Optional CUDA_VISIBLE_DEVICES override for both child processes")
    args = parser.parse_args()
    if args.ready_timeout <= 0 or (args.device_id is not None and args.device_id < 0):
        parser.error("Use a positive readiness timeout and a nonnegative device ID")
    evaluate(args)


if __name__ == "__main__":
    main()
