"""Download public frozen model assets to an external root (plan only by default)."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

MODELS = {
    'xr1-robocasa': {'repository': 'XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365',
        'revision': '3a6d0293bfa90759d34a7fc48c2c62413cd7bcf4', 'repo_type': 'model'},
    'xr1-robodojo': {'repository': 'RoboDojo-Benchmark/RoboDojo',
        'revision': '0e0739f55524af015344a2b31e791cb3486d589d', 'repo_type': 'dataset',
        'allow_patterns': ['ckpt/RoboDojo/Xiaomi_Robotics_1/**']},
    'robodojo-processor': {'repository': 'Qwen/Qwen3-VL-4B-Instruct',
        'revision': 'ebb281ec70b05090aa6165b016eac8ec08e71b17', 'repo_type': 'model',
        'allow_patterns': ['*.json', '*.txt', '*.jinja', '*.model']},
    'dinov2': {'url': 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth',
        'filename': 'dinov2_vitb14_pretrain.pth'},
}


def sha256(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root', required=True)
    p.add_argument('--names', nargs='+', choices=list(MODELS), required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    package = Path(__file__).resolve().parents[1]
    root = Path(a.output_root).resolve()
    if root == package or package in root.parents:
        raise ValueError('Model assets must stay outside the submission source')
    plan = {name: {**MODELS[name], 'directory': str(root / name)} for name in a.names}
    if not a.execute:
        print(json.dumps({'mode': 'plan_only', 'models': plan}, indent=2))
        return
    for name, source in plan.items():
        target = Path(source['directory'])
        target.mkdir(parents=True, exist_ok=True)
        if 'repository' in source:
            from huggingface_hub import snapshot_download, hf_hub_download
            snapshot_download(repo_id=source['repository'], revision=source['revision'], repo_type=source['repo_type'],
                              allow_patterns=source.get('allow_patterns'), local_dir=target, max_workers=4)
            if name=='robodojo-processor':
                # The pinned native model asks for this Hub ID without a revision.
                # Populate its main ref only when the small config matches our pinned snapshot.
                cached=Path(hf_hub_download(source['repository'],'config.json',revision='main',cache_dir=root/'hub-cache'))
                if cached.read_bytes()!=(target/'config.json').read_bytes():
                    raise ValueError('Upstream Qwen main config changed from the pinned processor; resolve the native config mapping before training')
        else:
            file = target / source['filename']
            if not file.exists():
                pending = file.with_suffix(file.suffix + '.part')
                with urllib.request.urlopen(source['url'], timeout=120) as response, pending.open('xb') as stream:
                    shutil.copyfileobj(response, stream, 8*1024*1024)
                if pending.stat().st_size == 0:
                    raise ValueError('Empty model download')
                pending.replace(file)
        hashes = {str(path.relative_to(target)): sha256(path) for path in sorted(target.rglob('*'))
                  if path.is_file() and '.cache' not in path.parts and path.name != 'download_receipt.json'}
        if not hashes:
            raise ValueError('No model files downloaded')
        (target / 'download_receipt.json').write_text(json.dumps({'source': source, 'sha256': hashes,
            'provenance': 'public pretrained model sources; experiment checkpoints are separate assets'}, indent=2), encoding='utf-8')
    print(json.dumps({'downloaded': list(plan), 'root': str(root)}, indent=2))


if __name__ == '__main__':
    main()
