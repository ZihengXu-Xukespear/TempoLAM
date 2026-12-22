"""Pool full-task instructions with the frozen native XR-1 contextual encoder."""
import argparse
import json
from pathlib import Path
import numpy as np
from tempolam.pipeline import read_raw_manifest
from tempolam.preprocessing import pooled_instruction


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'checkpoint', 'processor', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--benchmark', choices=['robocasa', 'robodojo'], required=True)
    p.add_argument('--policy-root')
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    rows = read_raw_manifest(a.manifest)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    if a.benchmark == 'robodojo':
        from tempolam.robodojo import NativeTrajectoryReader, load_robodojo_bridge
        reader = NativeTrajectoryReader(a.checkpoint, a.processor, a.policy_root)
        tokenizer = reader.processor.tokenizer
        bridge = load_robodojo_bridge(a.checkpoint, a.device, False, policy_root=a.policy_root)
    else:
        from transformers import AutoProcessor
        from tempolam.xr1 import load_native
        tokenizer = AutoProcessor.from_pretrained(a.processor, trust_remote_code=True, use_fast=False).tokenizer
        bridge = load_native(a.checkpoint, a.device)
    vectors = {}
    for row in rows:
        instruction = row['instruction']
        if instruction not in vectors:
            vector = pooled_instruction(bridge.model, tokenizer, instruction, a.device)[0].float().cpu().numpy()
            if vector.shape != (2560,) or not np.isfinite(vector).all():
                raise ValueError('Native contextual instruction must be finite [2560]')
            vectors[instruction] = vector
        np.save(out / (row['id'] + '.npy'), vectors[instruction], allow_pickle=False)
    (out / 'receipt.json').write_text(json.dumps({'trajectories': len(rows),
        'distinct_instructions': len(vectors), 'language_width': 2560}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
