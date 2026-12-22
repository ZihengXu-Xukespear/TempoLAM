"""Extract frozen DINO/UVD features for an exported simulation manifest."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from tempolam.preprocessing import DINOFeatures, discover_boundaries
from tempolam.pipeline import read_raw_manifest, resolve_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'raw-root', 'output', 'dinov2-source', 'dinov2-weights', 'uvd-config'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=16)
    a = p.parse_args()
    if a.batch_size < 1:
        p.error('batch-size must be positive')
    rows = read_raw_manifest(a.manifest)
    root = Path(a.raw_root).resolve()
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=False)
    settings = json.loads(Path(a.uvd_config).read_text(encoding='utf-8'))
    model = DINOFeatures(a.dinov2_source, a.dinov2_weights, a.device)
    for row in rows:
        frame_list = resolve_path(root, row['frames'])
        paths = json.loads(frame_list.read_text(encoding='utf-8'))
        chunks = []
        for start in range(0, len(paths), a.batch_size):
            images = []
            try:
                for path in paths[start:start+a.batch_size]:
                    with Image.open(resolve_path(frame_list.parent, path)) as image:
                        images.append(image.convert('RGB'))
                chunks.append(model(images).float().cpu().numpy())
            finally:
                for image in images:
                    image.close()
        if not chunks:
            raise ValueError('No images: ' + row['id'])
        features = np.concatenate(chunks)
        bounds = discover_boundaries(features, **settings)
        np.savez_compressed(output / (row['id'] + '.npz'), visual=features, boundaries=bounds)
    (output / 'receipt.json').write_text(json.dumps({'trajectories': len(rows), 'uvd': settings,
        'feature_width': 1536, 'primary_view_from_export_manifest': True}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
