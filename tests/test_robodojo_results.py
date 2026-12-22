import argparse
import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_robodojo as runner
import normalize_robodojo_results as receipts


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def episodes():
    return [dict(id=f"case-{idx}", group="Precision", task="fixture", seed=42, layout_id=idx) for idx in range(2)]


def official():
    return {"eval_time": 2, "success_rate": .5, "score": 68.75, "details": {
        "0": {"layout_id": 1, "success": False, "score": .375},
        "1": {"layout_id": 0, "success": True, "score": 1.}}}


class OfficialReceipts(unittest.TestCase):
    def test_layout_matching_preserves_native_score_units(self):
        groups = receipts.plan_groups(episodes(), smoke=True)
        rows = list(receipts.detail_rows(official(), groups["fixture", 42]))
        self.assertEqual([(r["id"], r["score"], r["success"]) for r in rows],
                         [("case-1", .375, False), ("case-0", 1., True)])

    def test_incomplete_scores_and_substituted_layouts_fail(self):
        group = receipts.plan_groups(episodes(), smoke=True)["fixture", 42]
        for key, value in [("eval_time", 1), ("score", .6875), ("success_rate", 50.)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                receipts.detail_rows(dict(official(), **{key: value}), group)
        for field, value in [("layout_id", 2), ("layout_id", 0), ("success", "False"), ("score", float("nan"))]:
            result = official()
            result["details"]["0"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                receipts.detail_rows(result, group)

    def test_generalize_counts_and_environment_names(self):
        plan = [dict(id=f"{scene}-{idx}", task="hang_mugs", group="Generalize", scene=scene,
                     seed=42, layout_id=idx) for scene in ["standard", "randomized"] for idx in range(25)]
        self.assertEqual(set(receipts.plan_groups(plan)), {("hang_mugs", 42), ("hang_mugs_random", 42)})
        with self.assertRaises(ValueError):
            receipts.plan_groups(plan[:-1])
        with self.assertRaises(ValueError):
            receipts.plan_groups([plan[0], dict(plan[0], id="separate-name")], smoke=True)

    def test_layout_id_indexes_numeric_sort_rather_than_filename_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            layouts = repo / "Assets/Eval_Layout/RoboDojo/arx_x5/42"
            for filename in ("fixture_100.json", "fixture_6.json", "other_0.json"):
                write_json(layouts / filename, {})
            group = receipts.plan_groups(episodes(), smoke=True)["fixture", 42]
            selected = receipts.layout_identity(repo, "fixture", "arx_x5", 42, group)
            self.assertEqual([selected[str(i)]["file"] for i in (0, 1)], ["fixture_6.json", "fixture_100.json"])
            group[0]["layout_sha256"] = "new-layout"
            with self.assertRaises(ValueError):
                receipts.layout_identity(repo, "fixture", "arx_x5", 42, group)

    def test_subprocess_lifecycle_normalization_and_stale_identity_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "checkout"
            weights = root / "model"
            config = root / "deploy.json"
            plan = root / "plan.json"
            out = root / "verification"
            model_file = weights / "last.ckpt/checkpoint/mp_rank_00_model_states.pt"
            model_file.parent.mkdir(parents=True)
            model_file.write_bytes(b"test-only-weight-identity")
            (weights / "config.py").write_text("")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            write_json(config, dict(bench_name="RoboDojo", policy_name="TempoLAM", protocol="ws",
                                    eval_batch=False, host="127.0.0.1", port=port, env_cfg_type="arx_x5",
                                    variant="native", model_dir=str(weights)))
            write_json(plan, episodes())
            layouts = repo / "Assets/Eval_Layout/RoboDojo/arx_x5/42"
            for idx in range(2):
                write_json(layouts / f"fixture_{idx}.json", {"test_layout": idx})
            xpl = repo / "XPolicyLab"
            xpl.mkdir()
            (xpl / "setup_policy_server.py").write_text(
                "import socket,json,sys\n"
                "p=json.load(open(sys.argv[-1]))\n"
                "with socket.socket() as server:\n"
                " server.bind((p['host'],p['port']));server.listen()\n"
                " while True: client,_=server.accept();client.close()\n")
            client = repo / "src/eval_client/main.py"
            client.parent.mkdir(parents=True)
            client.write_text("import os,sys,json,pathlib\n"
                              "arg=lambda field: sys.argv[sys.argv.index(field)+1]\n"
                              "target=pathlib.Path('eval_result/RoboDojo')/arg('--task_name')/'TempoLAM'/arg('--env_cfg_type')/(arg('--seed')+'_'+arg('--additional_info'))/os.environ['ROBODOJO_RUN_ID']\n"
                              "target.mkdir(parents=True)\n"
                              f"(target/'_result.json').write_text(json.dumps({official()!r}))\n")
            args = argparse.Namespace(robodojo_root=repo, config=config, plan=plan, output=out,
                                      simulator_python=sys.executable, policy_python=sys.executable, ready_timeout=15,
                                      device_id=None, smoke=True)
            def socket_closed():
                with socket.socket() as conn:
                    conn.settimeout(1)
                    self.assertNotEqual(conn.connect_ex(("127.0.0.1", port)), 0)
            with mock.patch.object(runner.subprocess, "check_output", return_value="arx_x5\n"), mock.patch.object(runner, "ensure_plugin"):
                runner.evaluate(args)
                socket_closed()
                self.assertEqual(receipts.read_json(out / "summary.json")["protocol"], "smoke")
                ledger = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
                self.assertEqual([(r["id"], r["score"]) for r in ledger], [("case-0", 1.), ("case-1", .375)])
                with self.assertRaises(FileExistsError):
                    runner.evaluate(args)
                args.output = root / "failed"
                client.write_text("raise SystemExit(3)\n")
                with self.assertRaises(runner.subprocess.CalledProcessError):
                    runner.evaluate(args)
                socket_closed()
                self.assertFalse((args.output / "summary.json").exists())
                model_file.write_text("changed")
                with self.assertRaisesRegex(ValueError, "Checkpoint identity"):
                    receipts.normalize(plan, config, receipts.read_json(out / "capture.json"), repo, root / "again.jsonl")


if __name__ == "__main__":
    unittest.main()
