import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tempolam.data import simulation_splits, training_statistics
from tempolam.pipeline import build_plan, execute_pipeline, load_pipeline, read_raw_manifest, camera_paths
from test_training import ToyFlow

ROOT = Path(__file__).resolve().parents[1]


def load_test_bridge(checkpoint, device, finetune):
    """Synthetic differentiable bridge, never a model/benchmark result."""
    return ToyFlow().to(device)


class SimulationPipelineTests(unittest.TestCase):
    def test_assignment_preservation_and_incomplete_pool_rejection(self):
        rows = [dict(id=str(i), task='task') for i in range(100)]
        split = simulation_splits(rows)
        self.assertEqual(sum(x['split'] == 'train' for x in split), 70)
        self.assertEqual(simulation_splits(split), split)
        rows[0]['split'] = 'val'
        with self.assertRaisesRegex(ValueError, 'Partially'):
            simulation_splits(rows)
        with self.assertRaisesRegex(ValueError, 'at least one'):
            simulation_splits([dict(id='one', task='task')])
        with self.assertRaisesRegex(ValueError, 'Open'):
            simulation_splits([dict(id='one', task='task', group='Open')])
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            simulation_splits([dict(id='one',task='task',split='holdout')])

    def make_config(self, root):
        raw = root / 'raw'
        raw.mkdir()
        rows = [dict(id=x, task='synthetic', instruction='synthetic instruction') for x in ('a', 'b')]
        (raw / 'manifest.json').write_text(json.dumps(rows))
        (root / 'uvd.json').write_text('{}')
        config = dict(benchmark='robocasa', variant='full', model={}, seed=42,
                      learning_rate=2e-5, unroll=2, effective_batch=2, finetune_backbone=False,
                      native_loader='test_simulation_pipeline:load_test_bridge')
        (root / 'training.json').write_text(json.dumps(config))
        values = dict(benchmark='robocasa', work_root='work', raw_root='raw', raw_manifest='raw/manifest.json',
                      training_config='training.json', xr1_checkpoint='assets', processor='assets',
                      dinov2_source='assets', dinov2_weights='assets/weights', uvd_config='uvd.json',
                      epochs=1, max_updates=2, device='cpu', evaluations=[])
        (root / 'assets').mkdir()
        (root / 'assets' / 'weights').write_text('synthetic test asset')
        (root / 'pipeline.json').write_text(json.dumps(values))
        return load_pipeline(root / 'pipeline.json', ROOT)

    def test_real_cpu_training_calibration_and_receipt_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = self.make_config(root)
            calls = []
            def runner(command, **kwargs):
                script = Path(command[1]).name
                calls.append(script)
                output = Path(command[command.index('--output')+1])
                if script in ('prepare_features.py', 'prepare_language.py'):
                    output.mkdir()
                    suffix = '.npz' if script == 'prepare_features.py' else '.npy'
                    for key in ('a', 'b'):
                        (output / (key + suffix)).write_bytes(b'fixture')
                elif script == 'prepare_training_data.py':
                    output.mkdir()
                    rng = np.random.default_rng(42)
                    entries = []
                    for key, split in (('a', 'train'), ('b', 'val')):
                        n = 9
                        arrays = dict(timestamps=np.arange(n)*.05,
                            visual=rng.normal(size=(n,1536)).astype('f'),
                            proprio=rng.normal(size=(n,60)).astype('f'),
                            commands=rng.normal(size=(n,60)).astype('f'),
                            language=rng.normal(size=2560).astype('f'), boundaries=np.array([0,4,8]),
                            query_indices=np.array([0,2,4,6]), observation_indices=np.array([0,2,4,6,8]))
                        np.savez(output / (key + '.npz'), **arrays)
                        for index in arrays['query_indices']:
                            torch.save({'action': torch.from_numpy(arrays['commands'][index:index+1])}, output / f'{key}-{index}.pt')
                        entries.append(dict(id=key, task='synthetic', split=split, features=key+'.npz',
                                            native_batch_pattern=key+'-{index}.pt'))
                    (output / 'manifest.json').write_text(json.dumps(entries))
                    (output / 'statistics.json').write_text(json.dumps(training_statistics(entries, output)))
                else:
                    import os
                    kwargs['env']['PYTHONPATH'] += os.pathsep + str(ROOT / 'tests')
                    subprocess.run(command, **kwargs)
            trained=execute_pipeline(cfg, ROOT, through='train', runner=runner)
            self.assertEqual(Path(trained['selected_checkpoint']).name,'best.pt')
            self.assertFalse(trained['complete'])
            result = execute_pipeline(cfg, ROOT, through='calibrate', resume=True, runner=runner)
            self.assertFalse(result['complete'])
            self.assertEqual(result['completed_through'], 'calibrate')
            ckpt = torch.load(result['selected_checkpoint'], weights_only=False)
            self.assertGreater(ckpt['updates'], 0)
            self.assertTrue((root / 'work/run/best.pt').is_file())
            self.assertTrue((root / 'work/run/calibrated.pt.calibration.json').is_file())
            before = len(calls)
            execute_pipeline(cfg, ROOT, through='calibrate', resume=True, runner=runner)
            self.assertEqual(before, len(calls))
            preserved=execute_pipeline(cfg, ROOT, through='features', resume=True, runner=runner)
            self.assertEqual(preserved['completed_through'],'calibrate')
            (root / 'raw/manifest.json').write_text('[]')
            with self.assertRaisesRegex(ValueError, 'changed'):
                execute_pipeline(cfg, ROOT, through='calibrate', resume=True, runner=runner)

    def test_lock_sidecars_and_config_collision(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            cfg=self.make_config(root)
            (root/'.work.pipeline.lock').write_text('external owner')
            with self.assertRaisesRegex(RuntimeError,'locked'):
                execute_pipeline(cfg,ROOT,through='features')
            (root/'raw/cameras.json').write_text(json.dumps({'right':['frame.png']}))
            self.assertEqual(camera_paths({'cameras_file':'cameras.json'},root/'raw'),
                             {'right':[str((root/'raw/frame.png').resolve())]})
            cfg['evaluations']=[dict(name='training',plan='plan.json',config='inference.json')]
            stages,_=build_plan(cfg,ROOT)
            self.assertIn(str((root/'work/config/evaluation/training.json').resolve()),stages[-1]['command'])

    def test_streaming_statistics_match_full_population(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);rng=np.random.default_rng(4);entries=[];states=[];effects=[]
            for i,n in enumerate((3,7,5)):
                state=rng.normal(size=(n,2)).astype('f');visual=rng.normal(size=(n,4)).astype('f')
                np.savez(root/f'{i}.npz',proprio=state,visual=visual,boundaries=[0,n-1])
                entries.append(dict(split='train',features=f'{i}.npz'))
                states.append(state);effects.append(visual[-1]-visual[0])
            result=training_statistics(entries,root)
            np.testing.assert_allclose(result['proprio_mean'],np.concatenate(states).astype('d').mean(0),atol=1e-10)
            np.testing.assert_allclose(result['proprio_std'],np.concatenate(states).astype('d').std(0),atol=1e-10)
            np.testing.assert_allclose(result['effect_scale'],np.stack(effects).astype('d').std(0),atol=1e-10)

    def test_failure_receipt_and_no_false_evaluation_completion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = self.make_config(root)
            with self.assertRaisesRegex(ValueError, 'evaluation plans'):
                execute_pipeline(cfg, ROOT)
            def fail(*args, **kwargs):
                raise subprocess.CalledProcessError(7, args[0])
            with self.assertRaises(subprocess.CalledProcessError):
                execute_pipeline(cfg, ROOT, through='features', runner=fail)
            receipt = json.loads((root / 'work/pipeline_receipt.json').read_text())
            self.assertFalse(receipt['complete'])
            self.assertEqual(receipt['stages']['features']['status'], 'failed')
            with self.assertRaisesRegex(FileExistsError, 'Incomplete'):
                execute_pipeline(cfg, ROOT, through='features', resume=True, runner=fail)

    def test_prepare_ignores_missing_evaluation_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            cfg=self.make_config(root)
            cfg.update(benchmark='robodojo', policy_root=str(root/'assets'),
                       evaluations=[dict(name='later',plan=str(root/'missing.json'),config=str(root/'missing-config.json'))])
            cfg['resolved_training']['benchmark']='robodojo'
            def fail(*args, **kwargs):
                raise RuntimeError('stage reached')
            with patch('tempolam.pipeline.source_identity', return_value='policy-hash') as identity, \
                    self.assertRaisesRegex(RuntimeError, 'stage reached'):
                execute_pipeline(cfg, ROOT, through='prepare', runner=fail)
            identity.assert_called_once_with(cfg['policy_root'])

    def test_partial_pipeline_does_not_require_finished_evaluation_config(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = self.make_config(root)
            cfg['evaluations'] = [{'name': 'pending'}]
            path = root / 'train_only.json'
            path.write_text(json.dumps(cfg))
            for stop in ('prepare', 'train', 'calibrate'):
                partial = load_pipeline(path, ROOT, through=stop)
                stages, _ = build_plan(partial, ROOT, through=stop)
                self.assertEqual(stages[-1]['name'], stop)
            with self.assertRaisesRegex(ValueError, 'Evaluation requires plan'):
                load_pipeline(path, ROOT)

    def test_evaluation_inputs_are_pinned_per_job(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            cfg=self.make_config(root)
            (root/'plan').write_text('[]')
            (root/'inference').write_text('{}')
            cfg['evaluations']=[dict(name='first',plan=str(root/'plan'),config=str(root/'inference'))]
            def runner(command, **kwargs):
                script=Path(command[1]).name
                work=root/'work'
                if script == 'evaluate.py':
                    out=Path(command[command.index('--output')+1])
                    out.mkdir(parents=True)
                    (out/'summary.json').write_text('{"complete":true}')
                else:
                    out=Path(command[command.index('--output')+1])
                    if script in ('prepare_features.py','prepare_language.py'):
                        out.mkdir()
                    elif script == 'prepare_training_data.py':
                        out.mkdir()
                    elif script == 'train.py':
                        out.mkdir()
                        for name in ('best.pt','last.pt','metrics.jsonl'):
                            (out/name).write_text('test')
                        (out/'training_summary.json').write_text('{"selected_checkpoint":"best.pt","optimizer_updates":1,"validation_checks":1,"best_val_action_loss":1}')
                    elif script == 'calibrate_boundary.py':
                        out.write_text('test')
                        Path(str(out)+'.calibration.json').write_text('{"split":"val","queries":1}')
            with patch('tempolam.pipeline.validate_stage'):
                execute_pipeline(cfg,ROOT,runner=runner)
                cfg['evaluations'].append(dict(name='second',plan=str(root/'plan'),config=str(root/'inference')))
                self.assertTrue(execute_pipeline(cfg,ROOT,resume=True,runner=runner)['complete'])
                (root/'plan').write_text('[1]')
                with self.assertRaisesRegex(ValueError,'Evaluation inputs changed'):
                    execute_pipeline(cfg,ROOT,resume=True,runner=runner)

    def test_atm_only_selects_best_and_robodojo_uses_native_chain(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = self.make_config(root)
            cfg['resolved_training']['variant'] = 'atm_only'
            stages, selected = build_plan(cfg, ROOT)
            self.assertNotIn('calibrate', [s['name'] for s in stages])
            self.assertEqual(selected.name, 'best.pt')
            cfg.update(benchmark='robodojo', policy_root='policy', robodojo_root='dojo',
                       policy_python='policy-python', simulator_python='sim-python',
                       evaluations=[dict(name='official', plan='plan.json', config='deploy.json')])
            stages, _ = build_plan(cfg, ROOT)
            self.assertIn('evaluate_robodojo.py', stages[-1]['command'][1])
            self.assertIn('--simulator-python', stages[-1]['command'])

    def test_robodojo_rpc_uses_obs_argument(self):
        spec = importlib.util.spec_from_file_location('callback', ROOT / 'integrations/robodojo/deploy.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        seen = []
        class Env:
            done = False
            def is_episode_end(self): return self.done
            def get_obs(self): return {'synthetic': True}
            def take_action(self, action): self.done = True
        class Client:
            def call(self, func_name, obs=None):
                if func_name == 'get_action': return [[0]]
                if func_name == 'record_executed': seen.append(obs)
        module.eval_one_episode(Env(), Client())
        self.assertEqual(seen, [0])


if __name__ == '__main__':
    unittest.main()
