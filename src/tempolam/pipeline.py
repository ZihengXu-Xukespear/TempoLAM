"""Simulation preparation/training orchestration with explicit completion receipts."""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path


def resolve_path(root, value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (Path(root) / path).resolve()


def read_raw_manifest(path):
    rows = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Expected a nonempty exported trajectory list')
    ids = [row.get('id', '') for row in rows]
    if len(set(ids)) != len(ids) or any(not isinstance(x, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', x) or x in ('.', '..') for x in ids):
        raise ValueError('Trajectory IDs must be unique simple filenames')
    for row in rows:
        if not row.get('task') or not row.get('instruction'):
            raise ValueError('Every trajectory requires task and full instruction')
        if str(row.get('group', '')).lower() == 'open':
            raise ValueError('Open evaluation data does not belong in the training pipeline')
        if row.get('split') not in (None, 'train', 'val', 'dev', 'test'):
            raise ValueError('Unknown trajectory split: ' + str(row.get('split')))
    return rows


def camera_paths(row, root, key='cameras'):
    """Load only one trajectory's image paths; never expand the full dataset manifest."""
    if key + '_file' in row:
        values=json.loads(resolve_path(root,row[key+'_file']).read_text(encoding='utf-8'))
    else:
        values=row[key]
    return {name:[str(resolve_path(root,p)) for p in paths] for name,paths in values.items()}


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def inventory(paths):
    """Lightweight change detector, not a claim of full data/checkpoint hashing."""
    result = hashlib.sha256()
    def add(item):
        stat=item.stat()
        result.update(json.dumps([str(item.resolve()),stat.st_size,stat.st_mtime_ns]).encode())
        result.update(b'\n')
    for value in paths:
        path = Path(value)
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_file():
            add(path)
        else:
            for directory, dirs, files in os.walk(path):
                dirs.sort()
                for name in sorted(files):
                    add(Path(directory)/name)
    return result.hexdigest()


def source_identity(path):
    """Hash tracked source contents, not simulator outputs created during a run."""
    path=Path(path)
    head=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
    names=subprocess.check_output(['git','-C',str(path),'ls-files','-z']).decode().split('\0')
    value=hashlib.sha256(head.encode())
    for name in sorted(filter(None,names)):
        file=path/name
        if file.is_file():
            value.update(name.encode())
            value.update(hashlib.sha256(file.read_bytes()).digest())
    return value.hexdigest()


def load_pipeline(path, package, through="evaluate"):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding='utf-8-sig'))
    if cfg.get('benchmark') not in ('robocasa', 'robodojo'):
        raise ValueError('Only simulation benchmarks robocasa/robodojo are included')
    for key in ('work_root', 'raw_manifest', 'raw_root', 'training_config', 'xr1_checkpoint',
                'processor', 'dinov2_source', 'dinov2_weights', 'uvd_config'):
        if not cfg.get(key):
            raise ValueError('Missing pipeline field: ' + key)
        cfg[key] = str(resolve_path(path.parent, cfg[key]))
    optional_paths = ['policy_root', 'hub_cache']
    if through == 'evaluate':
        optional_paths.extend(('robodojo_root', 'policy_python', 'simulator_python'))
    for key in optional_paths:
        if cfg.get(key):
            cfg[key] = str(resolve_path(path.parent, cfg[key]))
    if cfg['benchmark'] == 'robodojo' and not cfg.get('policy_root'):
        raise ValueError('RoboDojo requires policy_root')
    if cfg['benchmark']=='robocasa' and cfg['processor']!=cfg['xr1_checkpoint']:
        raise ValueError('RoboCasa uses the processor from the same native checkpoint in preparation and inference')
    work, package = Path(cfg['work_root']), Path(package).resolve()
    if work == package or package in work.parents:
        raise ValueError('Generated data, models and logs must be outside the source package')
    for key in ('raw_root','xr1_checkpoint','processor','dinov2_source','dinov2_weights'):
        asset=Path(cfg[key])
        if work == asset or work in asset.parents or asset in work.parents:
            raise ValueError('work_root must not overlap asset paths: ' + key)
    epochs = cfg.setdefault('epochs', 10)
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError('epochs must be a positive execution setting')
    if cfg.get('max_updates') is not None and (not isinstance(cfg['max_updates'], int) or cfg['max_updates'] < 1):
        raise ValueError('max_updates must be positive')
    training = json.loads(Path(cfg['training_config']).read_text(encoding='utf-8'))
    if training.get('benchmark') != cfg['benchmark']:
        raise ValueError('Training configuration benchmark differs')
    if training.get('variant') not in ('full', 'ece_only', 'atm_only'):
        raise ValueError('Train a TempoLAM variant; frozen native baselines use the official evaluator directly')
    if training.get('finetune_backbone', False):
        raise ValueError('These simulation recipes freeze the native backbone')
    if cfg['benchmark'] == 'robodojo':
        training['native_loader_kwargs'] = dict(training.get('native_loader_kwargs', {}), policy_root=cfg['policy_root'])
    cfg['resolved_training'] = training
    if through != 'evaluate':
        # Do not parse unfinished job definitions or resolve simulator paths.
        cfg['evaluations'] = []
        return cfg
    for job in cfg.setdefault('evaluations', []):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', job.get('name', '')):
            raise ValueError('Evaluation names must be simple unique directory names')
        for key in ('plan', 'config'):
            if not job.get(key):
                raise ValueError('Evaluation requires ' + key)
            job[key] = str(resolve_path(path.parent, job[key]))
    if len({x['name'].casefold() for x in cfg['evaluations']}) != len(cfg['evaluations']):
        raise ValueError('Repeated evaluation name')
    return cfg


def build_plan(cfg, package, python=sys.executable, through="evaluate"):
    package, work = Path(package), Path(cfg['work_root'])
    def command(script, **args):
        result = [python, str(package / 'scripts' / script)]
        for key, value in args.items():
            if value is not None:
                result += ['--' + key.replace('_', '-'), str(value)]
        return result
    common = dict(manifest=cfg['raw_manifest'], output=work / 'features')
    stages = [dict(name='features', command=command('prepare_features.py', **common,
        raw_root=cfg['raw_root'], dinov2_source=cfg['dinov2_source'], dinov2_weights=cfg['dinov2_weights'],
        uvd_config=cfg['uvd_config'], device=cfg.get('device', 'cuda')), outputs=[str(work / 'features')])]
    stages.append(dict(name='language', command=command('prepare_language.py', manifest=cfg['raw_manifest'],
        checkpoint=cfg['xr1_checkpoint'], processor=cfg['processor'], benchmark=cfg['benchmark'],
        policy_root=cfg.get('policy_root'), output=work / 'language', device=cfg.get('device', 'cuda')),
        outputs=[str(work / 'language')]))
    stages.append(dict(name='prepare', command=command('prepare_training_data.py', manifest=cfg['raw_manifest'],
        raw_root=cfg['raw_root'], feature_root=work / 'features', language_root=work / 'language',
        output=work / 'prepared', benchmark=cfg['benchmark'], checkpoint=cfg['xr1_checkpoint'],
        processor=cfg['processor'], policy_root=cfg.get('policy_root')), outputs=[str(work / 'prepared')]))
    stages.append(dict(name='train', command=command('train.py', config=work / 'config' / 'training.json',
        manifest=work / 'prepared' / 'manifest.json', data_root=work / 'prepared',
        statistics=work / 'prepared' / 'statistics.json', xr1_checkpoint=cfg['xr1_checkpoint'],
        epochs=cfg['epochs'], max_updates=cfg.get('max_updates'), device=cfg.get('device', 'cuda'), output=work / 'run'),
        outputs=[str(work / 'run' / name) for name in ('best.pt', 'last.pt', 'training_summary.json', 'metrics.jsonl')]))
    selected = work / 'run' / 'best.pt'
    if cfg['resolved_training']['variant'] in ('full', 'ece_only'):
        selected = work / 'run' / 'calibrated.pt'
        stages.append(dict(name='calibrate', command=command('calibrate_boundary.py', checkpoint=work / 'run' / 'best.pt',
            manifest=work / 'prepared' / 'manifest.json', data_root=work / 'prepared', output=selected,
            device=cfg.get('calibration_device', cfg.get('device', 'cuda'))), outputs=[str(selected), str(selected) + '.calibration.json']))
    if through != 'evaluate':
        stop = next((i for i, stage in enumerate(stages) if stage['name'] == through), None)
        if stop is None and through == 'calibrate' and selected.name == 'best.pt':
            stop = len(stages)-1
        if stop is None:
            raise ValueError('Unknown stopping stage')
        return stages[:stop+1], selected
    for job in cfg['evaluations']:
        for key in ('plan','config'):
            if not job.get(key):
                raise ValueError('Evaluation requires ' + key)
        args = dict(config=work / 'config' / 'evaluation' / (job['name'] + '.json'), plan=job['plan'], output=work / 'evaluation' / job['name'])
        script = 'evaluate.py'
        if cfg['benchmark'] == 'robodojo':
            script = 'evaluate_robodojo.py'
            for key in ('robodojo_root', 'policy_python', 'simulator_python'):
                if not cfg.get(key):
                    raise ValueError('RoboDojo evaluation needs ' + key)
                args[key] = cfg[key]
        stages.append(dict(name='evaluate-' + job['name'], command=command(script, **args),
            outputs=[str(work / 'evaluation' / job['name'])]))
    return stages, selected


def validate_stage(stage, cfg):
    work = Path(cfg['work_root'])
    name = stage['name']
    if name in ('features', 'language'):
        suffix = '.npz' if name == 'features' else '.npy'
        for row in read_raw_manifest(cfg['raw_manifest']):
            path = work / name / (row['id'] + suffix)
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError('Missing exported array: ' + str(path))
    elif name == 'prepare':
        from .data import Episode, load_manifest, simulation_splits
        rows = load_manifest(work / 'prepared' / 'manifest.json')
        simulation_splits(rows)
        for row in rows:
            ep = Episode(row, work / 'prepared')
            for index in ep.queries:
                cache = work / 'prepared' / row['native_batch_pattern'].format(index=int(index))
                if not cache.is_file() or cache.stat().st_size == 0:
                    raise ValueError('Missing native action cache: ' + str(cache))
    elif name == 'train':
        summary = json.loads((work / 'run' / 'training_summary.json').read_text())
        if summary.get('selected_checkpoint') != 'best.pt' or summary.get('optimizer_updates', 0) < 1 or summary.get('validation_checks', 0) < 1 or not math.isfinite(summary.get('best_val_action_loss', math.inf)):
            raise ValueError('Training did not produce a validated best checkpoint')
    elif name == 'calibrate':
        summary = json.loads((work / 'run' / 'calibrated.pt.calibration.json').read_text())
        if summary.get('split') != 'val' or summary.get('queries', 0) < 1:
            raise ValueError('Calibration did not use validation queries')
    elif name.startswith('evaluate-'):
        summary = json.loads((Path(stage['outputs'][0]) / 'summary.json').read_text())
        if summary.get('complete') is not True:
            raise ValueError('Incomplete evaluation cannot close the pipeline')


def _execute_pipeline(cfg, package, through='evaluate', resume=False, runner=subprocess.run):
    stages, selected = build_plan(cfg, package, through=through)
    if through == 'evaluate' and not cfg['evaluations']:
        raise ValueError('Supply frozen evaluation plans, or explicitly stop with --through train/calibrate')
    work = Path(cfg['work_root'])
    # Pin code and small configuration content; bulk assets use metadata inventory.
    code = {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('src', 'scripts') for p in sorted((Path(package) / folder).rglob('*.py'))}
    input_files = [cfg[key] for key in ('raw_manifest', 'training_config', 'uvd_config')]
    small_inputs = {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in input_files}
    asset_roots = [cfg[key] for key in ('raw_root', 'xr1_checkpoint', 'processor', 'dinov2_source', 'dinov2_weights')]
    if cfg.get('hub_cache'):
        asset_roots.append(cfg['hub_cache'])
    upstream = {'policy_root': source_identity(cfg['policy_root'])} if cfg.get('policy_root') else {}
    training_cfg={k:v for k,v in cfg.items() if k not in ('evaluations','robodojo_root','policy_python','simulator_python')}
    identity = digest_json({'config': training_cfg, 'code': code, 'inputs': small_inputs, 'asset_metadata': inventory(asset_roots), 'upstream_source':upstream})
    receipt_path = work / 'pipeline_receipt.json'
    if work.exists():
        if not resume or not receipt_path.is_file():
            raise FileExistsError('Use a new work_root, or --resume for a matching pipeline receipt')
        receipt = json.loads(receipt_path.read_text())
        if receipt['identity'] != identity:
            raise ValueError('Inputs/configuration/source changed; use a new work_root')
    else:
        work.mkdir(parents=True)
        receipt = {'identity': identity, 'benchmark': cfg['benchmark'], 'stages': {}, 'complete': False,
                   'bulk_asset_check': 'path_size_mtime_not_content_hash', 'historical_results_reproduced': False}
    def save():
        pending = receipt_path.with_suffix('.tmp')
        pending.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        pending.replace(receipt_path)
    (work / 'config').mkdir(exist_ok=True)
    (work / 'config' / 'evaluation').mkdir(exist_ok=True)
    (work / 'config' / 'training.json').write_text(json.dumps(cfg['resolved_training'], indent=2), encoding='utf-8')
    jobs = cfg['evaluations'] if through == 'evaluate' else []
    evaluation_identities = {}
    eval_runtime = {}
    if jobs and cfg['benchmark'] == 'robodojo':
        eval_runtime = {key: cfg[key] for key in ('robodojo_root','policy_python','simulator_python')}
        eval_runtime['source'] = source_identity(cfg['robodojo_root'])
    for job in jobs:
        # Each evaluation is pinned separately so future jobs can be added on resume.
        eval_inputs = {key: hashlib.sha256(Path(job[key]).read_bytes()).hexdigest() for key in ('plan','config')}
        stage_name = 'evaluate-' + job['name']
        evaluation_identities[stage_name] = digest_json([job,eval_inputs,eval_runtime,str(selected)])
        old = receipt['stages'].get(stage_name)
        if old and old.get('evaluation_identity') != evaluation_identities[stage_name]:
            raise ValueError('Evaluation inputs changed: ' + job['name'] + '; use a new evaluation name')
        inference = json.loads(Path(job['config']).read_text())
        inference.update(tempolam_checkpoint=str(selected), dinov2_source=cfg['dinov2_source'], dinov2_weights=cfg['dinov2_weights'], variant=cfg['resolved_training']['variant'])
        inference['xr1_checkpoint' if cfg['benchmark'] == 'robocasa' else 'model_dir'] = cfg['xr1_checkpoint']
        if cfg['benchmark'] == 'robodojo':
            inference['vlm_processor_path'] = cfg['processor']
        (work / 'config' / 'evaluation' / (job['name'] + '.json')).write_text(json.dumps(inference, indent=2), encoding='utf-8')
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(Path(package) / 'src'), env.get('PYTHONPATH', '')])
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    if cfg.get('hub_cache'):
        env['HF_HUB_CACHE']=cfg['hub_cache']
        env['HF_HUB_OFFLINE']='1'
    for stage in stages:
        old = receipt['stages'].get(stage['name'])
        if old and old['status'] == 'complete':
            if old['output_inventory'] != digest_json(inventory(stage['outputs'])):
                raise ValueError('Completed stage output changed: ' + stage['name'])
            continue
        if old or any(Path(p).exists() for p in stage['outputs']):
            raise FileExistsError('Incomplete stage outputs preserved: ' + stage['name'] + '; use a new work_root or inspect and resume the underlying training CLI explicitly')
        receipt['complete'] = False
        receipt['stages'][stage['name']] = {'status': 'running', 'command': stage['command']}
        if stage['name'] in evaluation_identities:
            receipt['stages'][stage['name']]['evaluation_identity'] = evaluation_identities[stage['name']]
        save()
        try:
            with (work / (stage['name'] + '.log')).open('w', encoding='utf-8') as log:
                runner(stage['command'], cwd=package, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            validate_stage(stage, cfg)
            receipt['stages'][stage['name']].update(status='complete', output_inventory=digest_json(inventory(stage['outputs'])))
        except BaseException as exc:
            receipt['stages'][stage['name']].update(status='failed', error=str(exc))
            save()
            raise
        save()
    # A shorter resume verifies a prefix without rolling back later progress.
    if jobs:
        receipt.update(complete=True, completed_through='evaluate')
    elif not receipt['complete']:
        completed = [name for name, item in receipt['stages'].items()
                     if item['status']=='complete' and not name.startswith('evaluate-')]
        receipt['completed_through'] = completed[-1]
    best=work/'run'/'best.pt'
    receipt['selected_checkpoint'] = str(selected) if selected.exists() else (str(best) if best.exists() else None)
    save()
    return receipt


def execute_pipeline(cfg, package, through='evaluate', resume=False, runner=subprocess.run):
    work=Path(cfg['work_root'])
    work.parent.mkdir(parents=True,exist_ok=True)
    lock=work.parent/('.'+work.name+'.pipeline.lock')
    try:
        stream=lock.open('x',encoding='utf-8')
    except FileExistsError:
        raise RuntimeError('Pipeline work root is locked; verify the owner before removing a stale lock: '+str(lock)) from None
    try:
        with stream:
            json.dump({'pid':os.getpid(),'work_root':str(work)},stream)
        return _execute_pipeline(cfg,package,through,resume,runner)
    finally:
        lock.unlink()
