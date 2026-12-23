"""Plan or execute exported simulation data -> training -> calibration -> evaluation."""
import argparse
import json
from pathlib import Path
from tempolam.pipeline import load_pipeline, build_plan, execute_pipeline


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--execute', action='store_true', help='Without this flag, print commands only')
    p.add_argument('--resume', action='store_true', help='Reuse only completed stages with unchanged input/output identities')
    p.add_argument('--through', choices=['features', 'language', 'prepare', 'train', 'calibrate', 'evaluate'], default='evaluate')
    a = p.parse_args()
    package = Path(__file__).resolve().parents[1]
    cfg = load_pipeline(a.config, package, through=a.through)
    if a.execute:
        result = execute_pipeline(cfg, package, a.through, a.resume)
    else:
        stages, selected = build_plan(cfg, package, through=a.through)
        result = {'mode': 'plan_only', 'stages': stages, 'selected_checkpoint': str(selected),
                  'evaluation_configured': bool(cfg['evaluations'])}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
