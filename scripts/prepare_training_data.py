"""Join exported simulation data, frozen features, splits and native batch caches."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from tempolam.data import Episode, simulation_splits, training_statistics
from tempolam.pipeline import read_raw_manifest, resolve_path, camera_paths
from tempolam.preprocessing import normalize_commands


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'raw-root', 'feature-root', 'language-root', 'output', 'checkpoint', 'processor'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--benchmark', choices=['robocasa', 'robodojo'], required=True)
    p.add_argument('--policy-root')
    a = p.parse_args()
    rows = simulation_splits(read_raw_manifest(a.manifest))
    root, out = Path(a.raw_root).resolve(), Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    features, language = Path(a.feature_root).resolve(), Path(a.language_root).resolve()
    if a.benchmark == 'robodojo':
        from prepare_robodojo import export_entry
        from tempolam.robodojo import NativeTrajectoryReader
        reader = NativeTrajectoryReader(a.checkpoint, a.processor, a.policy_root)
        entries = []
        for row in rows:
            row = dict(row)
            row['trajectory_json'] = str(resolve_path(root, row['trajectory_json']))
            row['visual_features_npz'] = str(features / (row['id'] + '.npz'))
            row['language_npy'] = str(language / (row['id'] + '.npy'))
            row['camera_frames'] = camera_paths(row,root,'camera_frames')
            entries.append(export_entry(reader, row, out, 30, 25., 'cpu'))
        (out / 'manifest.json').write_text(json.dumps(entries, indent=2), encoding='utf-8')
    else:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(a.processor, trust_remote_code=True, use_fast=False)
        entries = []
        (out / 'episodes').mkdir()
        for row in rows:
            with np.load(features / (row['id'] + '.npz'), allow_pickle=False) as f:
                arrays = {key: f[key] for key in ('visual', 'boundaries')}
            with np.load(resolve_path(root, row['telemetry']), allow_pickle=False) as f:
                arrays.update({key: f[key] for key in ('timestamps', 'proprio', 'query_indices')})
                arrays['commands'] = normalize_commands(f['raw_commands'], processor.action_config['robocasa365'])
            arrays['language'] = np.load(language / (row['id'] + '.npy'), allow_pickle=False)
            n = len(arrays['timestamps'])
            if not np.allclose(np.diff(arrays['timestamps']), .05, rtol=0., atol=1e-5):
                raise ValueError('RoboCasa requires complete 20 Hz control rows')
            for key, shape in {'visual': (n, 1536), 'proprio': (n, 60), 'commands': (n, 60), 'language': (2560,)}.items():
                if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
                    raise ValueError('Invalid ' + key + ' for ' + row['id'])
            arrays['observation_indices'] = np.arange(0, n, 2, dtype=np.int64)
            entry = {key: row[key] for key in ('id', 'task', 'split', 'instruction')}
            entry['features'] = 'episodes/' + row['id'] + '.npz'
            cameras=camera_paths(row,root)
            camera_file=out/'episodes'/(row['id']+'.cameras.json')
            camera_file.write_text(json.dumps(cameras),encoding='utf-8')
            entry['cameras_file']=str(camera_file)
            entry['camera_root']=str(root)
            entry['truncated'] = bool(row.get('truncated', False))
            if any(len(paths) != n for paths in cameras.values()):
                raise ValueError('Camera/control rows differ for ' + row['id'])
            np.savez_compressed(out / entry['features'], **arrays)
            Episode(entry, out)
            entries.append(entry)
        initial = out / 'split_manifest.json'
        initial.write_text(json.dumps(entries, indent=2), encoding='utf-8')
        subprocess.run([sys.executable, str(Path(__file__).with_name('prepare_native_batches.py')),
            '--manifest', str(initial), '--data-root', str(out), '--processor', a.processor,
            '--robot-type', 'robocasa365', '--horizon', '16', '--output', str(out / 'native_batches'),
            '--output-manifest', str(out / 'manifest.json')], check=True)
    (out / 'statistics.json').write_text(json.dumps(training_statistics(entries, out), indent=2), encoding='utf-8')
    (out / 'split_receipt.json').write_text(json.dumps({'seed': 42, 'trajectories': len(entries),
        'train': sum(row['split'] == 'train' for row in entries), 'val': sum(row['split'] == 'val' for row in entries),
        'existing_assignments_preserved': True, 'statistics_split': 'train'}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
